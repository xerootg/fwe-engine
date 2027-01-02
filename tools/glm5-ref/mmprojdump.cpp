// mmprojdump: the fork's mtmd image embeddings for the tiny glm5v projector.
//
// usage: mmprojdump TEXT.gguf MMPROJ.gguf THREADS OUT_DIR WxH [WxH ...]
//
// Loads the tiny text model and the tiny mmproj, builds each WxH synthetic
// image (pixel (x, y), channel c = (x*37 + y*101 + c*67 + (x*y) % 251) & 255, the pattern of
// `fwe_glm5_fixture::mmproj::synthetic_rgb`), encodes it on the CPU backend and prints one line
// per image:
//
//   W H n_tokens n_embd fnv
//
// where fnv is FNV-1a 64 (the fork's offset basis) of the embeddings' little-endian f32 bytes.
// The raw embeddings go to OUT_DIR/emb_WxH.bin (int32 n_tokens, int32 n_embd, then f32 values).
#include "llama.h"
#include "mtmd.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t fnv1a64(const void * data, size_t len) {
    const unsigned char * p = (const unsigned char *) data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s TEXT.gguf MMPROJ.gguf THREADS OUT_DIR WxH [WxH ...]\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.n_threads = atoi(argv[3]);
    cp.warmup = false;
    cp.print_timings = false;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) {
        fprintf(stderr, "cannot load %s\n", argv[2]);
        return 1;
    }
    const int n_embd = llama_model_n_embd_inp(model);
    for (int a = 5; a < argc; a++) {
        int w = 0, h = 0;
        if (sscanf(argv[a], "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0) {
            fprintf(stderr, "bad size %s\n", argv[a]);
            return 2;
        }
        std::vector<unsigned char> rgb((size_t) w * h * 3);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int c = 0; c < 3; c++) {
                    rgb[((size_t) y * w + x) * 3 + c] =
                        (unsigned char) ((x * 37 + y * 101 + c * 67 + (x * y) % 251) & 255);
                }
            }
        }
        mtmd_bitmap * bmp = mtmd_bitmap_init(w, h, rgb.data());
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const char * marker = mtmd_get_marker(ctx);
        mtmd_input_text text = { marker, strlen(marker), false, true };
        const mtmd_bitmap * bitmaps[1] = { bmp };
        if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) {
            fprintf(stderr, "tokenize failed for %s\n", argv[a]);
            return 1;
        }
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                continue;
            }
            if (mtmd_encode_chunk(ctx, chunk) != 0) {
                fprintf(stderr, "encode failed for %s\n", argv[a]);
                return 1;
            }
            const size_t n_tok = mtmd_input_chunk_get_n_tokens(chunk);
            const float * emb = mtmd_get_output_embd(ctx);
            const size_t bytes = n_tok * (size_t) n_embd * sizeof(float);
            printf("%d %d %zu %d %016llx\n", w, h, n_tok, n_embd,
                   (unsigned long long) fnv1a64(emb, bytes));
            std::string path = std::string(argv[4]) + "/emb_" + argv[a] + ".bin";
            FILE * f = fopen(path.c_str(), "wb");
            if (!f) {
                fprintf(stderr, "cannot write %s\n", path.c_str());
                return 1;
            }
            int32_t hdr[2] = { (int32_t) n_tok, (int32_t) n_embd };
            if (fwrite(hdr, sizeof(int32_t), 2, f) != 2 || fwrite(emb, 1, bytes, f) != bytes) {
                fprintf(stderr, "write failed for %s\n", path.c_str());
                fclose(f);
                return 1;
            }
            if (fclose(f) != 0) {
                fprintf(stderr, "close failed for %s\n", path.c_str());
                return 1;
            }
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
    }
    mtmd_free(ctx);
    llama_model_free(model);
    return 0;
}
