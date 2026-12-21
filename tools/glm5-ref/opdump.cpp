// opdump: reference golds and op dumps for a glm5-next GGUF, from the llama.cpp fork's CPU build.
//
// For each prompt (one line of space-separated token ids in PROMPTS), in a fresh context: decode the
// prompt as one batch, then N_GEN greedy tokens one at a time (argmax, lowest id on equal logits).
// With --seqs all prompts (of one length) are sequences 0, 1, ... of one context instead: one batch
// holds every prompt, then each step one batch holds every sequence's next token.
// Prints one JSON document per prompt on stdout, as a line, the moment that prompt is done and
// flushed, so a run that is stopped keeps the prompts it finished:
//   {"gguf_fnv1a64": hex, "prompt": [ids], "generated": [ids], "logits_fnv": [hex per step],
//    "chain": hex, "ties": {"router_columns_checked": n, "indexer_columns_checked": m, "found": [...]}}
// Step 0 is the prompt's last row, step s >= 1 the row after the s-th generated token's decode.
// logits_fnv is FNV-1a 64 (with the fork's offset basis, see FNV_INIT) over the f32 bytes of the full
// logits row; chain is the same digest over the concatenation of the prompt's rows in step order.
// The fork's LLAMA_LOGITS_FNV prints the same per-row digests; its chain runs over the whole process,
// so it equals this chain only for the first prompt. The ties are the prompt's own: the argmax ties,
// then the tie detector's counts of the columns it examined and the ties it found (below).
// gguf_fnv1a64 is the FNV-1a 64 of the model file, hashed while the prompts decode.
//
// --observe turns on the scheduler eval callback, which is needed for the tie detector and the dumps:
//   ties     every ffn_moe_probs_biased-* column with two equal values among its n_expert_used + 1
//            largest (the order of the chosen experts is the order their outputs are summed in), and
//            every indexer_score-* column with more finite pools than the pool budget whose budget-th
//            and next largest are equal (the top-k order between equals is unspecified in the fork,
//            so a fixture must have none); a non-finite router value fails the run.
//            Without --observe too: every greedy step whose largest logit is not unique.
//   --dump NAMES   comma-separated tensor names as the graph names them (for example hc_pre-3);
//            every evaluation of each is written to OUT/p<prompt>-s<step>-<name>.bin as raw f32 (F16
//            is widened, I32 written as is); a name the graph uses k > 0 times before in the same
//            evaluation (hc_mixes-3 for the attention and then the FFN side) gets <name>.<k>.bin.
//            One line per file in OUT/manifest.tsv:
//            file, name, type, ne0..ne3
//            Inputs of fused ops that the graph leaves unnamed can be asked for by these names
//            (IL is the layer):
//              kda_{q,k,v}_conv_x-IL  ssm_conv's input window: the conv state, then the new columns
//              kda_{q,k}_l2-IL        gated_delta_net's L2-normalised q and k
//              kda_gated-IL           the input of the output projection kda_out-IL
//              mla_q-IL               the per-head queries that attn_k_b absorbs (q_absorbed-IL)
//              mla_cache-IL           the latent cache rows flash attention reads (F16, every cell
//                                     of the view)
//              mla_mask-IL            the mask flash attention reads (the selection, F16)
//              mla_fattn-IL           flash attention's output, before attn_v_b
//              kpool_pool_mask-IL     the pool visibility mask the lightning indexer adds (F16)
//              kpool_top_k-IL         the top-k pool ids the selection mask keeps (I32, unordered)
//              kpool_pool_idxs-IL     each listed pool's member cells (I32, n_kv for padding)
//              kpool_tail-IL          each token's tail cells (I32, n_kv where there is none)
//            With --seqs, every file is named after prompt 0.
// The golds must not depend on --observe; run_fork.sh checks that.
//
// usage: opdump MODEL PROMPTS N_GEN THREADS [--observe] [--seqs] [--dump NAMES --out DIR]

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
#include <thread>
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
    uint64_t router_cols = 0, indexer_cols = 0;   // of the prompt being decoded
    std::vector<std::string> ties;                // the detector's, of the prompt being decoded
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

// columns of a [n, cols] score tensor: is the k-th largest (1-based) equal to the (k+1)-th, or, with
// ordered, are any two of the k+1 largest equal?
static void check_ties(Observer & o, const ggml_tensor * t, uint32_t k, bool finite_only, bool ordered, uint64_t & checked) {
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
        for (uint32_t i = ordered ? 0 : k - 1; i < k; ++i) {
            if (col[i] == col[i + 1]) {
                std::ostringstream s;
                s << t->name << " prompt " << o.prompt << " step " << o.step << " column " << c << " value " << col[i];
                o.ties.push_back(s.str());
                break;
            }
        }
    }
}

// the unnamed fused-op inputs (see the header) that node t carries, by dump name
static std::vector<std::pair<std::string, const ggml_tensor *>> op_inputs(const ggml_tensor * t) {
    int il;
    char x;
    if (t->op == GGML_OP_SSM_CONV && sscanf(t->src[1]->name, "blk.%d.ssm_conv1d_%c.weight", &il, &x) == 2) {
        return {{std::string("kda_") + x + "_conv_x-" + std::to_string(il), t->src[0]}};
    }
    if (t->op == GGML_OP_GATED_DELTA_NET && sscanf(t->src[3]->name, "kda_g1-%d", &il) == 1) {
        const std::string l = "-" + std::to_string(il);
        return {{"kda_q_l2" + l, t->src[0]}, {"kda_k_l2" + l, t->src[1]}};
    }
    if (t->op == GGML_OP_MUL_MAT && sscanf(t->name, "kda_out-%d", &il) == 1) {
        return {{"kda_gated-" + std::to_string(il), t->src[1]}};
    }
    if (t->op == GGML_OP_MUL_MAT && sscanf(t->src[0]->name, "blk.%d.", &il) == 1 &&
            std::string(t->src[0]->name) == "blk." + std::to_string(il) + ".attn_k_b.weight") {
        return {{"mla_q-" + std::to_string(il), t->src[1]}};
    }
    if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[3] && sscanf(t->src[3]->name, "kq_mask_dsa-%d", &il) == 1) {
        const std::string l = "-" + std::to_string(il);
        return {{"mla_cache" + l, t->src[1]}, {"mla_mask" + l, t->src[3]}, {"mla_fattn" + l, t}};
    }
    if (t->op == GGML_OP_LIGHTNING_INDEXER && sscanf(t->name, "indexer_score-%d", &il) == 1) {
        return {{"kpool_pool_mask-" + std::to_string(il), t->src[3]}};
    }
    if (t->op == GGML_OP_TOP_K_MASK && sscanf(t->name, "indexer_sel-%d", &il) == 1) {
        const std::string l = "-" + std::to_string(il);
        return {{"kpool_top_k" + l, t->src[1]}, {"kpool_pool_idxs" + l, t->src[3]}, {"kpool_tail" + l, t->src[4]}};
    }
    return {};
}

static void write_dump(Observer & o, const std::string & name, const ggml_tensor * t) {
    const std::vector<float> v = dense(t);
    const std::string evaluation = "p" + std::to_string(o.prompt) + "-s" + std::to_string(o.step);
    if (evaluation != o.evaluation) { o.evaluation = evaluation; o.occurrences.clear(); }
    const int k = o.occurrences[name]++;
    const std::string file = evaluation + "-" + name + (k ? "." + std::to_string(k) : "") + ".bin";
    std::ofstream f(o.out + "/" + file, std::ios::binary);
    f.write((const char *) v.data(), v.size()*sizeof(float));
    o.manifest << file << '\t' << name << '\t' << ggml_type_name(t->type) << '\t'
               << t->ne[0] << '\t' << t->ne[1] << '\t' << t->ne[2] << '\t' << t->ne[3] << '\n';
}

static bool observe(ggml_tensor * t, bool ask, void * ud) {
    Observer & o = *(Observer *) ud;
    const bool router = starts_with(t->name, "ffn_moe_probs_biased-");
    const bool indexer = starts_with(t->name, "indexer_score-");
    const bool dumped = o.dump.count(t->name) != 0;
    std::vector<std::pair<std::string, const ggml_tensor *>> inputs;
    for (const auto & in : op_inputs(t)) {
        if (o.dump.count(in.first)) inputs.push_back(in);
    }
    if (ask) {
        return router || indexer || dumped || !inputs.empty();
    }
    if (router) {
        for (float x : dense(t)) {
            if (!std::isfinite(x)) { fprintf(stderr, "non-finite router score in %s\n", t->name); exit(1); }
        }
        check_ties(o, t, o.n_expert_used, false, true, o.router_cols);
    }
    if (indexer) check_ties(o, t, o.n_top_pool, true, false, o.indexer_cols);
    // the op has run and nothing after it has, so its inputs still hold their values
    for (const auto & in : inputs) write_dump(o, in.first, in.second);
    if (dumped) write_dump(o, t->name, t);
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
        fprintf(stderr, "usage: opdump MODEL PROMPTS N_GEN THREADS [--observe] [--seqs] [--dump NAMES --out DIR]\n");
        return 2;
    }
    const char * model_path = argv[1];
    const auto prompts = read_prompts(argv[2]);
    const int n_gen = atoi(argv[3]);
    const int threads = atoi(argv[4]);
    Observer obs;
    bool observe_on = false;
    bool seqs = false;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--observe") observe_on = true;
        else if (a == "--seqs") seqs = true;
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
    // the model file's digest is hashed while the prompts decode and joined before the first line
    uint64_t gguf_hash = 0;
    std::thread hasher([&] { gguf_hash = file_fnv(model_path); });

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

    // groups of prompts decoded together in one context: each prompt alone, or with --seqs all of
    // them as parallel sequences (prompt i is sequence i)
    std::vector<std::vector<size_t>> groups;
    if (seqs) {
        groups.emplace_back();
        for (size_t pi = 0; pi < prompts.size(); ++pi) {
            if (prompts[pi].size() != prompts[0].size()) { fprintf(stderr, "--seqs needs prompts of one length\n"); return 2; }
            groups[0].push_back(pi);
        }
    } else {
        for (size_t pi = 0; pi < prompts.size(); ++pi) groups.push_back({pi});
    }
    size_t max_prompt = 0;
    for (const auto & p : prompts) max_prompt = std::max(max_prompt, p.size());

    struct Result { std::vector<llama_token> generated; std::string fnvs; uint64_t chain = FNV_INIT; };
    std::vector<Result> results(prompts.size());
    std::vector<std::vector<std::string>> argmax_ties(prompts.size());
    auto ids = [](const std::vector<llama_token> & v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
        return s + "]";
    };
    for (const auto & group : groups) {
        const uint32_t n_seq = (uint32_t) group.size();
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_seq * (uint32_t) (max_prompt + n_gen + 16);
        cp.n_batch = cp.n_ubatch = n_seq * (uint32_t) max_prompt;
        cp.n_seq_max = n_seq;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.no_perf = true;
        if (observe_on) {
            cp.cb_eval = observe;
            cp.cb_eval_user_data = &obs;
        }
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

        obs.prompt = (int) group[0];
        obs.router_cols = obs.indexer_cols = 0;
        obs.ties.clear();
        llama_batch b = llama_batch_init((int32_t) (n_seq * max_prompt), 0, 1);
        std::vector<int32_t> last(n_seq); // batch index of each sequence's logits row
        std::vector<llama_token> next(n_seq, 0);
        for (int step = 0; step <= n_gen; ++step) {
            obs.step = step;
            b.n_tokens = 0;
            for (uint32_t s = 0; s < n_seq; ++s) {
                const auto & prompt = prompts[group[s]];
                const size_t n = step == 0 ? prompt.size() : 1;
                for (size_t t = 0; t < n; ++t) {
                    const int32_t i = b.n_tokens++;
                    b.token[i] = step == 0 ? prompt[t] : next[s];
                    b.pos[i] = (llama_pos) (step == 0 ? t : prompt.size() - 1 + step);
                    b.n_seq_id[i] = 1;
                    b.seq_id[i][0] = (llama_seq_id) s;
                    b.logits[i] = t + 1 == n;
                    last[s] = i;
                }
            }
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at step %d\n", step); return 1; }
            for (uint32_t s = 0; s < n_seq; ++s) {
                const size_t pi = group[s];
                Result & r = results[pi];
                const float * logits = llama_get_logits_ith(ctx, last[s]);
                const uint64_t h = fnv_step(FNV_INIT, (const uint8_t *) logits, (size_t) n_vocab*sizeof(float));
                r.chain = fnv_step(r.chain, (const uint8_t *) logits, (size_t) n_vocab*sizeof(float));
                r.fnvs += (step ? ", \"" : "\"") + hex(h) + "\"";
                if (step == n_gen) continue;
                for (int i = 0; i < n_vocab; ++i) {
                    if (!std::isfinite(logits[i])) { fprintf(stderr, "non-finite logit at prompt %zu step %d\n", pi, step); return 1; }
                }
                llama_token best = 0;
                for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
                for (int i = best + 1; i < n_vocab; ++i) {
                    if (logits[i] == logits[best]) {
                        argmax_ties[pi].push_back("argmax prompt " + std::to_string(pi) + " step " + std::to_string(step));
                        break;
                    }
                }
                next[s] = best;
                r.generated.push_back(best);
            }
        }
        llama_batch_free(b);
        llama_free(ctx);
        if (group[0] == 0 && hasher.joinable()) hasher.join();
        // one line per prompt, flushed; with --seqs the detector's ties are all named after prompt 0
        for (uint32_t s = 0; s < n_seq; ++s) {
            const size_t pi = group[s];
            const Result & r = results[pi];
            std::vector<std::string> found = argmax_ties[pi];
            if (n_seq == 1) found.insert(found.end(), obs.ties.begin(), obs.ties.end());
            std::string line = "{\"gguf_fnv1a64\": \"" + hex(gguf_hash) + "\", \"prompt\": " + ids(prompts[pi]) +
                    ", \"generated\": " + ids(r.generated) + ", \"logits_fnv\": [" + r.fnvs + "], \"chain\": \"" + hex(r.chain) + "\", \"ties\": {";
            if (observe_on) {
                line += "\"router_columns_checked\": " + std::to_string(obs.router_cols) +
                        ", \"indexer_columns_checked\": " + std::to_string(obs.indexer_cols) + ", ";
            }
            line += "\"found\": [";
            for (size_t i = 0; i < found.size(); ++i) line += (i ? ", \"" : "\"") + found[i] + "\"";
            line += "]}}\n";
            fputs(line.c_str(), stdout);
            fflush(stdout);
        }
    }
    if (hasher.joinable()) hasher.join();
    llama_model_free(model);
    return 0;
}
