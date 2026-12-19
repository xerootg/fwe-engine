// quantdump: the fork CPU build's dequantization and vec_dot results for every quantized tensor of a GGUF.
//
// usage: quantdump MODEL.gguf              one line per quantized tensor (the golds)
//        quantdump MODEL.gguf NAME         one line per row of tensor NAME: row index, dot as f32 bits
//
// A gold line is "name type rows cols deq_fnv dot_fnv vec_dot_type act_fnv flat_dot tie_fnv", where
//   deq_fnv  digests every row as dequantized by the type's to_float (f32 little-endian bytes),
//   dot_fnv  digests every row's vec_dot (one f32 each) against the activation below, quantized by
//            the vec_dot_type's from_float,
//   act_fnv  digests those quantized activation bytes,
//   flat_dot is the f32 bits of one vec_dot over the whole tensor read as a single row, minus its
//            last block (so the per-block f32 accumulation runs long and Q8_0 ends on an odd
//            block), against the activation below extended to that length, and
//   tie_fnv  digests the vec_dot_type's quantization of the tie activation of `cols` elements:
//            in each block of 256, element 0 is 0.3, element 255 is -0.3 (the first of two equal
//            magnitudes sets the scale) and element c is (c % 200 - 99.5) / s with s = -127 / 0.3,
//            so the scaled elements land on or next to half-integers and the rounding of the
//            scaling product decides them.
// The activations are libm-free so any implementation can rebuild them exactly:
//   h = c * 0x9E3779B1 (mod 2^32); h ^= h >> 15; h *= 0x2C1B3C6D; h ^= h >> 12;
//   x[c] = ((int32_t) (h >> 8) - 0x800000) / 8388608.0f      (exact, in [-1, 1))
// Digests are FNV-1a 64 with the fork's basis (FORK_FNV_BASIS in fwe-glm5-fixture).
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static const uint64_t FNV_BASIS = 1469598103934665603ULL;

static uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 0x100000001b3ULL; }
    return h;
}

static float activation(uint32_t c) {
    uint32_t h = c * 0x9E3779B1u;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    return (float) ((int32_t) (h >> 8) - 0x800000) / 8388608.0f;
}

static float tie_activation(uint32_t c) {
    const float max = 0.3f;
    const float s = -127.0f / max;
    if (c % 256 == 0) return max;
    if (c % 256 == 255) return -max;
    return ((float) (c % 200) - 99.5f) / s;
}

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 3) { fprintf(stderr, "usage: quantdump MODEL.gguf [TENSOR]\n"); return 2; }
    ggml_cpu_init();
    ggml_context * ctx = nullptr;
    gguf_init_params params = { false, &ctx };
    gguf_context * g = gguf_init_from_file(argv[1], params);
    if (!g) { fprintf(stderr, "open failed\n"); return 1; }
    const char * only = argc == 3 ? argv[2] : nullptr;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char * name = gguf_get_tensor_name(g, i);
        if (only && strcmp(only, name) != 0) continue;
        ggml_tensor * t = ggml_get_tensor(ctx, name);
        if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_I32) continue;
        const int64_t cols = t->ne[0], rows = ggml_nrows(t);
        const auto * tt = ggml_get_type_traits(t->type);
        const auto * ct = ggml_get_type_traits_cpu(t->type);
        std::vector<float> row(cols), x(cols);
        for (int64_t c = 0; c < cols; ++c) x[c] = activation((uint32_t) c);
        std::vector<uint8_t> xq(ggml_row_size(ct->vec_dot_type, cols));
        ggml_get_type_traits_cpu(ct->vec_dot_type)->from_float(x.data(), xq.data(), cols);
        uint64_t hd = FNV_BASIS, hv = FNV_BASIS;
        for (int64_t r = 0; r < rows; ++r) {
            const char * src = (const char *) t->data + r * t->nb[1];
            tt->to_float(src, row.data(), cols);
            hd = fnv(hd, row.data(), cols * sizeof(float));
            float d = 0.0f;
            ct->vec_dot(cols, &d, 0, src, 0, xq.data(), 0, 1);
            hv = fnv(hv, &d, sizeof d);
            if (only) {
                uint32_t bits;
                memcpy(&bits, &d, sizeof bits);
                printf("%lld %08x\n", (long long) r, bits);
            }
        }
        if (!only) {
            const int64_t flat = rows * cols - ggml_blck_size(t->type);
            std::vector<float> fx(flat), tx(cols);
            for (int64_t c = 0; c < flat; ++c) fx[c] = activation((uint32_t) c);
            for (int64_t c = 0; c < cols; ++c) tx[c] = tie_activation((uint32_t) c);
            std::vector<uint8_t> fq(ggml_row_size(ct->vec_dot_type, flat)), tq(ggml_row_size(ct->vec_dot_type, cols));
            ggml_get_type_traits_cpu(ct->vec_dot_type)->from_float(fx.data(), fq.data(), flat);
            ggml_get_type_traits_cpu(ct->vec_dot_type)->from_float(tx.data(), tq.data(), cols);
            float fd = 0.0f;
            ct->vec_dot(flat, &fd, 0, t->data, 0, fq.data(), 0, 1);
            uint32_t fbits;
            memcpy(&fbits, &fd, sizeof fbits);
            printf("%s %s %lld %lld %016llx %016llx %s %016llx %08x %016llx\n", name, ggml_type_name(t->type),
                (long long) rows, (long long) cols, (unsigned long long) hd, (unsigned long long) hv,
                ggml_type_name(ct->vec_dot_type), (unsigned long long) fnv(FNV_BASIS, xq.data(), xq.size()), fbits,
                (unsigned long long) fnv(FNV_BASIS, tq.data(), tq.size()));
        }
    }
    gguf_free(g);
    ggml_free(ctx);
    return 0;
}
