// clampdump: the fork CPU build's clamped SwiGLU on built inputs that reach the clamp, which the
// tiny GGUF's own activations never do (their gate and up values stay far below the limit).
//
// usage: clampdump MODEL.gguf OUT_DIR
//
// Writes raw f32 files and OUT_DIR/manifest.tsv in opdump's format (file, name, type, ne0..ne3),
// named as step 0 of prompt 0 so the component tests read them like any other dump:
//   swiglu_gate, swiglu_up, swiglu_out   ggml_swiglu_clamp on one built row of N_EMBD values
//   ffn_x                                 the dense FFN input: COLS built columns of N_EMBD values
//   ffn_gate, ffn_up, ffn_swiglu, ffn_out blk.0's dense FFN on ffn_x, as build_ffn builds it:
//                                         gate and up mul_mat, ggml_swiglu_clamp, down mul_mat
// The limit is blk.0's entry of glm5-next.swiglu_clamp_shexp. The built values are libm-free so any
// implementation can rebuild them exactly (quantdump.cpp's activation, h(c) in [-1, 1)):
//   swiglu_gate[c] = SPECIAL[c] for c < 14, else 24 h(c);  swiglu_up[c] = 24 h(c + 4096)
//   ffn_x[c, j]    = 4^(j+1) h(c + N_EMBD j)  (column j scaled by 4, 16, 64: none, some and most of
//                                           the gate and up values past the limit)
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static const int COLS = 3;
static const float SPECIAL[14] = {-1e30f, -100.0f, -10.5f, -10.0f, -9.999f, -1.0f, -0.0f,
                                  0.0f,   1.0f,    9.999f, 10.0f,  10.5f,   100.0f, 1e30f};

static float h(uint32_t c) {
    uint32_t x = c * 0x9E3779B1u;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    return (float) ((int32_t) (x >> 8) - 0x800000) / 8388608.0f;
}

static void dump(std::ofstream & manifest, const std::string & out, const char * name, const ggml_tensor * t) {
    const std::string file = std::string("p0-s0-") + name + ".bin";
    std::ofstream f(out + "/" + file, std::ios::binary);
    f.write((const char *) t->data, ggml_nbytes(t));
    manifest << file << '\t' << name << "\tf32\t" << t->ne[0] << '\t' << t->ne[1] << '\t' << t->ne[2] << '\t'
             << t->ne[3] << '\n';
}

int main(int argc, char ** argv) {
    if (argc != 3) { fprintf(stderr, "usage: clampdump MODEL.gguf OUT_DIR\n"); return 2; }
    ggml_cpu_init();
    ggml_context * wctx = nullptr;
    gguf_init_params params = { false, &wctx };
    gguf_context * g = gguf_init_from_file(argv[1], params);
    if (!g) { fprintf(stderr, "open failed\n"); return 1; }
    const int64_t key = gguf_find_key(g, "glm5-next.swiglu_clamp_shexp");
    if (key < 0 || gguf_get_kv_type(g, key) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, key) != GGUF_TYPE_FLOAT32 ||
        gguf_get_arr_n(g, key) == 0) {
        fprintf(stderr, "no f32 array swiglu_clamp_shexp\n");
        return 1;
    }
    const float limit = ((const float *) gguf_get_arr_data(g, key))[0];
    ggml_tensor * w_gate = ggml_get_tensor(wctx, "blk.0.ffn_gate.weight");
    ggml_tensor * w_up   = ggml_get_tensor(wctx, "blk.0.ffn_up.weight");
    ggml_tensor * w_down = ggml_get_tensor(wctx, "blk.0.ffn_down.weight");
    if (!w_gate || !w_up || !w_down) { fprintf(stderr, "no dense FFN in blk.0\n"); return 1; }
    const int64_t n_embd = w_gate->ne[0];

    ggml_init_params cp = { 64u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(cp);
    ggml_tensor * sg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
    ggml_tensor * su = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
    for (int64_t c = 0; c < n_embd; ++c) {
        ((float *) sg->data)[c] = c < 14 ? SPECIAL[c] : 24.0f * h((uint32_t) c);
        ((float *) su->data)[c] = 24.0f * h((uint32_t) c + 4096);
    }
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, COLS);
    float scale = 1.0f;
    for (int j = 0; j < COLS; ++j) {
        scale *= 4.0f;
        for (int64_t c = 0; c < n_embd; ++c) {
            ((float *) x->data)[j * n_embd + c] = scale * h((uint32_t) (c + n_embd * j));
        }
    }
    ggml_tensor * s_out = ggml_swiglu_clamp(ctx, sg, su, limit);
    ggml_tensor * up    = ggml_mul_mat(ctx, w_up, x);
    ggml_tensor * gate  = ggml_mul_mat(ctx, w_gate, x);
    ggml_tensor * act   = ggml_swiglu_clamp(ctx, gate, up, limit);
    ggml_tensor * y     = ggml_mul_mat(ctx, w_down, act);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, s_out);
    ggml_build_forward_expand(gf, y);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 1; }

    const std::string out = argv[2];
    std::ofstream manifest(out + "/manifest.tsv");
    dump(manifest, out, "swiglu_gate", sg);
    dump(manifest, out, "swiglu_up", su);
    dump(manifest, out, "swiglu_out", s_out);
    dump(manifest, out, "ffn_x", x);
    dump(manifest, out, "ffn_gate", gate);
    dump(manifest, out, "ffn_up", up);
    dump(manifest, out, "ffn_swiglu", act);
    dump(manifest, out, "ffn_out", y);
    gguf_free(g);
    ggml_free(ctx);
    ggml_free(wctx);
    return 0;
}
