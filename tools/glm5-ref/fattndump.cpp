// fattndump: the fork CPU build's flash attention at GLM-5.3-Flash's real latent width (512) on built
// inputs, as the latent attention layers call it (F32 queries, an F16 cache whose rows are keys and
// values both, an F16 selection mask of 0 and -inf, scale 1/16). The tiny GGUF's latent is 64
// wide, one F16 dot chunk, and its cache views are 256 cells; these cases cover the 8-chunk dot,
// partial and multiple cache tiles, queries that see nothing and the split-KV path.
//
// usage: fattndump OUT_DIR
//
// Writes raw f32 files (F16 tensors widened) and OUT_DIR/manifest.tsv in opdump's format (file,
// name, type, ne0..ne3), named as step 0 of prompt 0:
//   <case>_q      [512, n_q, heads] F32    q[d, i, hd] = 2 h(d + 512 (i + n_q hd))
//   <case>_cache  [512, cells] F16         the F16 rounding of 2 h(d + 512 c + 2^24)
//   <case>_mask   [cells, n_q] F16         0 where query i sees cell c, else -inf: i % 7 == 5 sees
//                                          nothing; otherwise c <= LAST + i and h(c + 4096 i + 2^25) > -0.4
//   <case>_out    [512, heads, n_q] F32    ggml_flash_attn_ext(q, cache, cache, mask, 1/16) on
//                                          THREADS threads
// Only the outputs need committing: h is clampdump.cpp's libm-free hash, so any implementation can
// rebuild the inputs. Cases (name: n_q, heads, cells, LAST, THREADS):
//   rows: 6, 64, 300, 150, 1       fewer queries than a tile, so one query at a time
//   tiled: 64, 2, 200, 150, 1      the tiled path over three full cache tiles and a partial one
//   split1, split4, split16: 1, 64, 700, 600, 1 / 4 / 16
//                                  one query over 512 cells or more: the cells split into one
//                                  chunk per thread (the last chunks of 16 see nothing)
//   edge4: 1, 64, 512, 511, 4      one query over exactly 512 cells: the first view size that splits
//   few4: 4, 8, 700, 600, 4        several queries over 700 cells do not split: one query at a time
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static const int64_t D = 512;

static float h(uint32_t c) {
    uint32_t x = c * 0x9E3779B1u;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    return (float) ((int32_t) (x >> 8) - 0x800000) / 8388608.0f;
}

static void dump(std::ofstream & manifest, const std::string & out, const std::string & name, const ggml_tensor * t) {
    const std::string file = "p0-s0-" + name + ".bin";
    std::vector<float> v(ggml_nelements(t));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *) t->data)[i]) : ((const float *) t->data)[i];
    }
    std::ofstream f(out + "/" + file, std::ios::binary);
    f.write((const char *) v.data(), v.size() * sizeof(float));
    manifest << file << '\t' << name << '\t' << ggml_type_name(t->type) << '\t' << t->ne[0] << '\t' << t->ne[1] << '\t'
             << t->ne[2] << '\t' << t->ne[3] << '\n';
}

static void run(std::ofstream & manifest, const std::string & out, const char * name, int64_t n_q, int64_t heads,
                int64_t cells, int64_t last, int threads) {
    ggml_init_params cp = { 256u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(cp);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_q, heads);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, cells, 1);
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cells, n_q);
    for (int64_t hd = 0; hd < heads; ++hd)
    for (int64_t i = 0; i < n_q; ++i)
    for (int64_t d = 0; d < D; ++d) {
        ((float *) q->data)[(hd * n_q + i) * D + d] = 2.0f * h((uint32_t) (d + D * (i + n_q * hd)));
    }
    for (int64_t c = 0; c < cells; ++c)
    for (int64_t d = 0; d < D; ++d) {
        ((ggml_fp16_t *) k->data)[c * D + d] = ggml_fp32_to_fp16(2.0f * h((uint32_t) (d + D * c + (1u << 24))));
    }
    for (int64_t i = 0; i < n_q; ++i)
    for (int64_t c = 0; c < cells; ++c) {
        const bool sees = i % 7 != 5 && c <= last + i && h((uint32_t) (c + 4096 * i + (1u << 25))) > -0.4f;
        ((ggml_fp16_t *) m->data)[i * cells + c] = ggml_fp32_to_fp16(sees ? 0.0f : -INFINITY);
    }
    ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, k, m, 1.0f / 16.0f, 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32); // as build_attn_mha sets it
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    if (ggml_graph_compute_with_ctx(ctx, gf, threads) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); exit(1); }
    const std::string n = name;
    dump(manifest, out, n + "_q", q);
    dump(manifest, out, n + "_cache", k);
    dump(manifest, out, n + "_mask", m);
    dump(manifest, out, n + "_out", o);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: fattndump OUT_DIR\n"); return 2; }
    ggml_cpu_init();
    const std::string out = argv[1];
    std::ofstream manifest(out + "/manifest.tsv");
    run(manifest, out, "rows", 6, 64, 300, 150, 1);
    run(manifest, out, "tiled", 64, 2, 200, 150, 1);
    run(manifest, out, "split1", 1, 64, 700, 600, 1);
    run(manifest, out, "split4", 1, 64, 700, 600, 4);
    run(manifest, out, "split16", 1, 64, 700, 600, 16);
    run(manifest, out, "edge4", 1, 64, 512, 511, 4);
    run(manifest, out, "few4", 4, 8, 700, 600, 4);
    return 0;
}
