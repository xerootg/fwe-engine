// opdump: reference golds and op dumps for a glm5-next GGUF, from the llama.cpp fork's CPU build.
//
// For each prompt (one line of space-separated token ids in PROMPTS), in a fresh context: decode the
// prompt as one batch, then N_GEN greedy tokens one at a time (argmax, lowest id on equal logits).
// Prints one JSON document on stdout:
//   {"gguf_fnv1a64": hex, "prompts": [{"prompt": [ids], "generated": [ids],
//     "logits_fnv": [hex per step], "chain": hex}], "ties": {...}}
// Step 0 is the prompt's last row, step s >= 1 the row after the s-th generated token's decode.
// logits_fnv is FNV-1a 64 (with the fork's offset basis, see FNV_INIT) over the f32 bytes of the full
// logits row; chain is the same digest over the concatenation of the prompt's rows in step order.
// The fork's LLAMA_LOGITS_FNV prints the same per-row digests; its chain runs over the whole process,
// so it equals this chain only for the first prompt.
//
// --observe turns on the scheduler eval callback, which is needed for the tie detector and the dumps:
//   ties     every ffn_moe_probs_biased-* column whose n_expert_used-th and next largest values are
//            equal, and every indexer_score-* column with more finite pools than the pool budget
//            whose budget-th and next largest are equal (the top-k order between equals is unspecified
//            in the fork, so a fixture must have none); a non-finite router value fails the run.
//            Without --observe too: every greedy step whose largest logit is not unique.
//   --dump NAMES   comma-separated tensor names as the graph names them (for example hc_pre-3);
//            every evaluation of each is written to OUT/p<prompt>-s<step>-<name>.bin as raw f32 (F16
//            is widened, I32 written as is); a name the graph uses k > 0 times before in the same
//            evaluation (hc_mixes-3 for the attention and then the FFN side) gets <name>.<k>.bin.
//            One line per file in OUT/manifest.tsv:
//            file, name, type, ne0..ne3
// The golds must not depend on --observe; run_fork.sh checks that.
//
// usage: opdump MODEL PROMPTS N_GEN THREADS [--observe] [--dump NAMES --out DIR]

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static uint64_t fnv_step(uint64_t h, const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i]) * 1099511628211ULL;
    }
    return h;
}
// the fork's LLAMA_LOGITS_FNV offset basis, one digit short of the standard 14695981039346656037
static const uint64_t FNV_INIT = 1469598103934665603ULL;

static std::string hex(uint64_t v) {
    char b[17];
    snprintf(b, sizeof b, "%016" PRIx64, v);
    return b;
}

struct Observer {
    std::set<std::string> dump;
    std::string out;
    int prompt = 0, step = 0;
    uint32_t n_expert_used = 0, n_top_pool = 0;
    uint64_t router_cols = 0, indexer_cols = 0;
    std::vector<std::string> ties;
    std::ofstream manifest;
    std::string evaluation;            // p<prompt>-s<step> of the occurrences counted below
    std::map<std::string, int> occurrences;
};

static float elem_f32(const ggml_tensor * t, const std::vector<uint8_t> & buf, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const size_t off = i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
    switch (t->type) {
        case GGML_TYPE_F32: { float v; memcpy(&v, &buf[off], 4); return v; }
        case GGML_TYPE_F16: { ggml_fp16_t v; memcpy(&v, &buf[off], 2); return ggml_fp16_to_fp32(v); }
        case GGML_TYPE_I32: { int32_t v; memcpy(&v, &buf[off], 4); float f; memcpy(&f, &v, 4); return f; }
        default: fprintf(stderr, "unsupported dump type %s for %s\n", ggml_type_name(t->type), t->name); exit(1);
    }
}

// rows of t (ne0 innermost) as dense f32 values, in ne order
static std::vector<float> dense(const ggml_tensor * t) {
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    std::vector<float> v;
    v.reserve(ggml_nelements(t));
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
        v.push_back(elem_f32(t, buf, i0, i1, i2, i3));
    }
    return v;
}

static bool starts_with(const char * s, const char * p) { return strncmp(s, p, strlen(p)) == 0; }

// columns of a [n, cols] score tensor: is the k-th largest (1-based) equal to the (k+1)-th?
static void check_ties(Observer & o, const ggml_tensor * t, uint32_t k, bool finite_only, uint64_t & checked) {
    const std::vector<float> v = dense(t);
    const int64_t n = t->ne[0], cols = ggml_nelements(t) / n;
    for (int64_t c = 0; c < cols; ++c) {
        std::vector<float> col;
        for (int64_t i = 0; i < n; ++i) {
            const float x = v[c*n + i];
            if (!finite_only || std::isfinite(x)) col.push_back(x);
        }
        if (col.size() <= k) continue;
        std::sort(col.begin(), col.end(), std::greater<float>());
        ++checked;
        if (col[k - 1] == col[k]) {
            std::ostringstream s;
            s << t->name << " prompt " << o.prompt << " step " << o.step << " column " << c << " value " << col[k];
            o.ties.push_back(s.str());
        }
    }
}

static bool observe(ggml_tensor * t, bool ask, void * ud) {
    Observer & o = *(Observer *) ud;
    const bool router = starts_with(t->name, "ffn_moe_probs_biased-");
    const bool indexer = starts_with(t->name, "indexer_score-");
    const bool dumped = o.dump.count(t->name) != 0;
    if (ask) {
        return router || indexer || dumped;
    }
    if (router) {
        for (float x : dense(t)) {
            if (!std::isfinite(x)) { fprintf(stderr, "non-finite router score in %s\n", t->name); exit(1); }
        }
        check_ties(o, t, o.n_expert_used, false, o.router_cols);
    }
    if (indexer) check_ties(o, t, o.n_top_pool, true, o.indexer_cols);
    if (dumped) {
        const std::vector<float> v = dense(t);
        const std::string evaluation = "p" + std::to_string(o.prompt) + "-s" + std::to_string(o.step);
        if (evaluation != o.evaluation) { o.evaluation = evaluation; o.occurrences.clear(); }
        const int k = o.occurrences[t->name]++;
        const std::string file = evaluation + "-" + t->name + (k ? "." + std::to_string(k) : "") + ".bin";
        std::ofstream f(o.out + "/" + file, std::ios::binary);
        f.write((const char *) v.data(), v.size()*sizeof(float));
        o.manifest << file << '\t' << t->name << '\t' << ggml_type_name(t->type) << '\t'
                   << t->ne[0] << '\t' << t->ne[1] << '\t' << t->ne[2] << '\t' << t->ne[3] << '\n';
    }
    return true;
}

static std::vector<std::vector<llama_token>> read_prompts(const char * path) {
    std::ifstream f(path);
    std::vector<std::vector<llama_token>> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        std::vector<llama_token> ids;
        long id;
        while (s >> id) ids.push_back((llama_token) id);
        out.push_back(ids);
    }
    return out;
}

static uint64_t file_fnv(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    uint64_t h = FNV_INIT;
    std::vector<uint8_t> buf(1 << 20);
    size_t n;
    while ((n = fread(buf.data(), 1, buf.size(), f)) > 0) h = fnv_step(h, buf.data(), n);
    fclose(f);
    return h;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: opdump MODEL PROMPTS N_GEN THREADS [--observe] [--dump NAMES --out DIR]\n");
        return 2;
    }
    const char * model_path = argv[1];
    const auto prompts = read_prompts(argv[2]);
    const int n_gen = atoi(argv[3]);
    const int threads = atoi(argv[4]);
    Observer obs;
    bool observe_on = false;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--observe") observe_on = true;
        else if (a == "--dump" && i + 1 < argc) {
            std::stringstream s(argv[++i]);
            std::string n;
            while (std::getline(s, n, ',')) obs.dump.insert(n);
        } else if (a == "--out" && i + 1 < argc) obs.out = argv[++i];
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!obs.dump.empty()) {
        if (obs.out.empty()) { fprintf(stderr, "--dump needs --out\n"); return 2; }
        observe_on = true;
        obs.manifest.open(obs.out + "/manifest.tsv");
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    {
        auto meta_u32 = [&](const char * key) {
            char buf[64];
            if (llama_model_meta_val_str(model, key, buf, sizeof buf) < 0) { fprintf(stderr, "missing %s\n", key); exit(1); }
            const long v = atol(buf);
            if (v <= 0) { fprintf(stderr, "bad %s: %s\n", key, buf); exit(1); }
            return (uint32_t) v;
        };
        obs.n_expert_used = meta_u32("glm5-next.expert_used_count");
        obs.n_top_pool = meta_u32("glm5-next.attention.indexer.top_k") / meta_u32("glm5-next.attention.indexer.kpool");
    }

    size_t max_prompt = 0;
    for (const auto & p : prompts) max_prompt = std::max(max_prompt, p.size());

    std::vector<std::string> argmax_ties;
    std::string json = "{\"gguf_fnv1a64\": \"" + hex(file_fnv(model_path)) + "\", \"prompts\": [";
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = (uint32_t) (max_prompt + n_gen + 16);
        cp.n_batch = cp.n_ubatch = (uint32_t) max_prompt;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.no_perf = true;
        if (observe_on) {
            cp.cb_eval = observe;
            cp.cb_eval_user_data = &obs;
        }
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

        obs.prompt = (int) pi;
        std::vector<llama_token> prompt = prompts[pi];
        std::vector<llama_token> generated;
        std::string fnvs;
        uint64_t chain = FNV_INIT;
        llama_token next = 0;
        for (int step = 0; step <= n_gen; ++step) {
            obs.step = step;
            llama_batch b = step == 0 ? llama_batch_get_one(prompt.data(), (int32_t) prompt.size())
                                      : llama_batch_get_one(&next, 1);
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at step %d\n", step); return 1; }
            const float * logits = llama_get_logits_ith(ctx, -1);
            const uint64_t h = fnv_step(FNV_INIT, (const uint8_t *) logits, (size_t) n_vocab*sizeof(float));
            chain = fnv_step(chain, (const uint8_t *) logits, (size_t) n_vocab*sizeof(float));
            fnvs += (step ? ", \"" : "\"") + hex(h) + "\"";
            if (step == n_gen) break;
            for (int i = 0; i < n_vocab; ++i) {
                if (!std::isfinite(logits[i])) { fprintf(stderr, "non-finite logit at prompt %zu step %d\n", pi, step); return 1; }
            }
            next = 0;
            for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[next]) next = i;
            for (int i = next + 1; i < n_vocab; ++i) {
                if (logits[i] == logits[next]) {
                    argmax_ties.push_back("argmax prompt " + std::to_string(pi) + " step " + std::to_string(step));
                    break;
                }
            }
            generated.push_back(next);
        }
        llama_free(ctx);

        auto ids = [](const std::vector<llama_token> & v) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
            return s + "]";
        };
        json += std::string(pi ? ", " : "") + "{\"prompt\": " + ids(prompt) + ", \"generated\": " + ids(generated) +
                ", \"logits_fnv\": [" + fnvs + "], \"chain\": \"" + hex(chain) + "\"}";
    }
    json += "]";
    std::vector<std::string> found = argmax_ties;
    found.insert(found.end(), obs.ties.begin(), obs.ties.end());
    json += ", \"ties\": {";
    if (observe_on) {
        json += "\"router_columns_checked\": " + std::to_string(obs.router_cols) +
                ", \"indexer_columns_checked\": " + std::to_string(obs.indexer_cols) + ", ";
    }
    json += "\"found\": [";
    for (size_t i = 0; i < found.size(); ++i) json += (i ? ", \"" : "\"") + found[i] + "\"";
    json += "]}";
    json += "}\n";
    fputs(json.c_str(), stdout);
    llama_model_free(model);
    return 0;
}
