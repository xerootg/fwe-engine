// mtpdump: reference NextN (MTP, graph_mtp) golds and op dumps for a glm5-next GGUF, from the
// llama.cpp fork's CPU build.
//
// Mirrors common/speculative.cpp (common_speculative_impl_draft_mtp):
//   1. Target context (embeddings_nextn = true, masked = false) decodes prompt [t_0 .. t_{N-1}] in
//      one batch, captures post-output_norm hidden rows h_0 .. h_{N-1}, and greedily selects
//      trunk_next = argmax(logits_{N-1}) (lowest token id on equal logits).
//   2. Draft context (LLAMA_CONTEXT_TYPE_MTP, embeddings_nextn = true, masked = true) catches up
//      positions 0 .. N-1 with output_logits = false:
//        pos 0     : (token = t_0,   state = [0.0f; n_embd])
//        pos k >= 1: (token = t_k,   state = h_{k-1})
//   3. Draft context runs N_CHAIN greedy chained draft steps (s = 0 .. N_CHAIN-1) with
//      output_logits = true:
//        s = 0     : pos = N,     token = trunk_next, state = h_{N-1}
//        s >= 1    : pos = N + s, token = draft_{s-1}, state = h_nextn from step s-1
//      recording per-step FNV-1a 64 (fork offset basis FNV_INIT) over the f32 draft logits and the
//      chained digest across all N_CHAIN draft steps.
//
// With --check-sync, also runs a second fresh MTP context that feeds catch-up positions 0 .. N-1
// one token per llama_process call (matching fwe's per-position sync_mtp_kv_from_trunk_col) and
// verifies every chained draft logit vector is bit-for-bit identical to batched catch-up.
//
// With --observe (and optional --dump NAMES --out DIR), attaches an eval callback during the
// N_CHAIN draft steps to check router/indexer top-k ties in the NextN block and write raw f32
// dumps p<prompt>-s<draft_step>-<name>.bin plus OUT/manifest.tsv.
//
// usage: mtpdump MODEL PROMPTS N_CHAIN THREADS [--observe] [--check-sync] [--dump NAMES --out DIR]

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

static const uint64_t FNV_INIT = 1469598103934665603ULL;

static std::string hex(uint64_t v) {
    char b[17];
    snprintf(b, sizeof b, "%016" PRIx64, v);
    return b;
}

struct Observer {
    bool active = false;
    std::set<std::string> dump;
    std::string out;
    int prompt = 0, step = 0;
    uint32_t n_expert_used = 0, n_top_pool = 0;
    uint64_t router_cols = 0, indexer_cols = 0;
    std::vector<std::string> ties;
    std::ofstream manifest;
    std::string evaluation;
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
    if (!o.active) return !ask;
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
        check_ties(o, t, o.n_expert_used, false, true, o.router_cols);
    }
    if (indexer) check_ties(o, t, o.n_top_pool, true, false, o.indexer_cols);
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
        if (!ids.empty()) out.push_back(ids);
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

static llama_token greedy_argmax(const float * logits, int n_vocab, const std::string & tag, std::vector<std::string> & argmax_ties) {
    for (int i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            fprintf(stderr, "non-finite logit at %s\n", tag.c_str());
            exit(1);
        }
    }
    llama_token best = 0;
    for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[best]) best = i;
    for (int i = best + 1; i < n_vocab; ++i) {
        if (logits[i] == logits[best]) {
            argmax_ties.push_back("argmax " + tag);
            break;
        }
    }
    return best;
}

static void add_mtp_entry(llama_batch_ext * batch, llama_token tok, llama_pos pos, const float * h_row, size_t n_embd, bool output_logits) {
    const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
    if (idx < 0) { fprintf(stderr, "llama_batch_ext_add_token failed (%d)\n", idx); exit(1); }
    if (!llama_batch_ext_set_pos(batch, idx, &pos)) { fprintf(stderr, "llama_batch_ext_set_pos failed\n"); exit(1); }
    llama_embd st = { h_row, 1, n_embd };
    if (!llama_batch_ext_set_embd_state(batch, idx, st)) { fprintf(stderr, "llama_batch_ext_set_embd_state failed\n"); exit(1); }
    if (!llama_batch_ext_set_output_logits(batch, idx, output_logits)) { fprintf(stderr, "llama_batch_ext_set_output_logits failed\n"); exit(1); }
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: mtpdump MODEL PROMPTS N_CHAIN THREADS [--observe] [--check-sync] [--dump NAMES --out DIR]\n");
        return 2;
    }
    const char * model_path = argv[1];
    const auto prompts = read_prompts(argv[2]);
    const int n_chain = atoi(argv[3]);
    const int threads = atoi(argv[4]);
    if (prompts.empty() || n_chain <= 0 || threads <= 0) {
        fprintf(stderr, "invalid prompts, N_CHAIN, or THREADS\n");
        return 2;
    }

    Observer obs;
    bool observe_on = false;
    bool check_sync = false;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--observe") observe_on = true;
        else if (a == "--check-sync") check_sync = true;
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
    mp.load_mtp = true;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_embd_i32 = llama_model_n_embd_out(model);
    if (n_embd_i32 <= 0) { fprintf(stderr, "bad n_embd_out %d\n", n_embd_i32); return 1; }
    const size_t n_embd = (size_t) n_embd_i32;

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

    struct PromptOut {
        llama_token trunk_next = 0;
        std::vector<llama_token> drafted;
        std::string fnvs;
        uint64_t chain = FNV_INIT;
    };
    std::vector<PromptOut> results(prompts.size());
    std::vector<std::string> argmax_ties;

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto & prompt = prompts[pi];
        const size_t n_prompt = prompt.size();
        obs.prompt = (int) pi;
        obs.active = false;

        // 1. Run target trunk to obtain trunk_next and unmasked h_0 .. h_{N-1}.
        llama_context_params cp_tgt = llama_context_default_params();
        cp_tgt.n_ctx = (uint32_t) (n_prompt + 16);
        cp_tgt.n_batch = cp_tgt.n_ubatch = (uint32_t) n_prompt;
        cp_tgt.n_seq_max = 1;
        cp_tgt.n_threads = cp_tgt.n_threads_batch = threads;
        cp_tgt.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp_tgt.no_perf = true;
        llama_context * ctx_tgt = llama_init_from_model(model, cp_tgt);
        if (!ctx_tgt) { fprintf(stderr, "target context failed\n"); return 1; }
        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);

        llama_batch_ext * b_tgt = llama_batch_ext_init(ctx_tgt);
        for (size_t t = 0; t < n_prompt; ++t) {
            const int32_t idx = llama_batch_ext_add_token(b_tgt, 0, prompt[t]);
            const llama_pos p = (llama_pos) t;
            llama_batch_ext_set_pos(b_tgt, idx, &p);
            llama_batch_ext_set_output_logits(b_tgt, idx, t + 1 == n_prompt);
        }
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b_tgt) != 0) {
            fprintf(stderr, "target prefill failed on prompt %zu\n", pi);
            return 1;
        }
        const float * tgt_logits = llama_get_logits_ith(ctx_tgt, (int32_t) (n_prompt - 1));
        const llama_token trunk_next = greedy_argmax(tgt_logits, n_vocab, "target prompt " + std::to_string(pi), argmax_ties);
        const float * h_tgt_raw = llama_get_embeddings_nextn(ctx_tgt);
        if (!h_tgt_raw) { fprintf(stderr, "missing target embeddings_nextn\n"); return 1; }
        std::vector<float> h_tgt(h_tgt_raw, h_tgt_raw + n_prompt * n_embd);
        llama_batch_ext_free(b_tgt);
        llama_free(ctx_tgt);

        auto run_dft = [&](bool single_token_catchup, bool with_observer, std::vector<std::vector<float>> & step_logits_out, PromptOut & pout) {
            llama_context_params cp_dft = llama_context_default_params();
            cp_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            cp_dft.n_ctx = (uint32_t) (n_prompt + n_chain + 16);
            cp_dft.n_batch = cp_dft.n_ubatch = (uint32_t) (n_prompt + n_chain + 16);
            cp_dft.n_seq_max = 1;
            cp_dft.n_threads = cp_dft.n_threads_batch = threads;
            cp_dft.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp_dft.no_perf = true;
            if (with_observer) {
                cp_dft.cb_eval = observe;
                cp_dft.cb_eval_user_data = &obs;
            }
            llama_context * ctx_dft = llama_init_from_model(model, cp_dft);
            if (!ctx_dft) { fprintf(stderr, "draft MTP context failed\n"); exit(1); }
            llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);
            llama_batch_ext * b_dft = llama_batch_ext_init(ctx_dft);

            std::vector<float> zero_h(n_embd, 0.0f);
            obs.active = false;
            if (single_token_catchup) {
                for (size_t k = 0; k < n_prompt; ++k) {
                    llama_batch_ext_clear(b_dft);
                    const float * h_row = (k == 0) ? zero_h.data() : (h_tgt.data() + (k - 1) * n_embd);
                    add_mtp_entry(b_dft, prompt[k], (llama_pos) k, h_row, n_embd, false);
                    if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft) != 0) {
                        fprintf(stderr, "single-token MTP catchup failed at k=%zu\n", k);
                        exit(1);
                    }
                }
            } else {
                llama_batch_ext_clear(b_dft);
                for (size_t k = 0; k < n_prompt; ++k) {
                    const float * h_row = (k == 0) ? zero_h.data() : (h_tgt.data() + (k - 1) * n_embd);
                    add_mtp_entry(b_dft, prompt[k], (llama_pos) k, h_row, n_embd, false);
                }
                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft) != 0) {
                    fprintf(stderr, "batched MTP catchup failed\n");
                    exit(1);
                }
            }

            pout = PromptOut{};
            pout.trunk_next = trunk_next;
            step_logits_out.clear();
            std::vector<float> cur_h(h_tgt.data() + (n_prompt - 1) * n_embd, h_tgt.data() + n_prompt * n_embd);
            llama_token cur_tok = trunk_next;

            for (int s = 0; s < n_chain; ++s) {
                if (with_observer) {
                    obs.step = s;
                    obs.active = true;
                }
                llama_batch_ext_clear(b_dft);
                add_mtp_entry(b_dft, cur_tok, (llama_pos) (n_prompt + s), cur_h.data(), n_embd, true);
                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, b_dft) != 0) {
                    fprintf(stderr, "MTP draft step %d failed\n", s);
                    exit(1);
                }
                obs.active = false;

                const float * d_logits = llama_get_logits_ith(ctx_dft, 0);
                if (!d_logits) { fprintf(stderr, "missing MTP logits at step %d\n", s); exit(1); }
                step_logits_out.emplace_back(d_logits, d_logits + n_vocab);

                const uint64_t h = fnv_step(FNV_INIT, (const uint8_t *) d_logits, (size_t) n_vocab * sizeof(float));
                pout.chain = fnv_step(pout.chain, (const uint8_t *) d_logits, (size_t) n_vocab * sizeof(float));
                pout.fnvs += (s ? ", \"" : "\"") + hex(h) + "\"";

                std::vector<std::string> local_ties;
                const llama_token next_dft = greedy_argmax(
                    d_logits, n_vocab,
                    "mtp prompt " + std::to_string(pi) + " step " + std::to_string(s),
                    with_observer || !observe_on ? argmax_ties : local_ties
                );
                pout.drafted.push_back(next_dft);

                const float * h_next = llama_get_embeddings_nextn_ith(ctx_dft, 0);
                if (!h_next) { fprintf(stderr, "missing MTP h_nextn at step %d\n", s); exit(1); }
                cur_h.assign(h_next, h_next + n_embd);
                cur_tok = next_dft;
            }

            llama_batch_ext_free(b_dft);
            llama_free(ctx_dft);
        };

        std::vector<std::vector<float>> batched_logits;
        run_dft(/*single_token_catchup=*/false, observe_on, batched_logits, results[pi]);

        if (check_sync) {
            std::vector<std::vector<float>> single_logits;
            PromptOut single_out;
            run_dft(/*single_token_catchup=*/true, /*with_observer=*/false, single_logits, single_out);
            for (int s = 0; s < n_chain; ++s) {
                if (memcmp(batched_logits[s].data(), single_logits[s].data(), (size_t) n_vocab * sizeof(float)) != 0) {
                    fprintf(stderr, "MTP batched vs single-token catchup mismatch at prompt %zu step %d\n", pi, s);
                    return 1;
                }
            }
        }
    }

    auto ids = [](const std::vector<llama_token> & v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
        return s + "]";
    };
    std::string json = "{\"gguf_fnv1a64\": \"" + hex(file_fnv(model_path)) + "\", \"prompts\": [";
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const PromptOut & r = results[pi];
        json += std::string(pi ? ", " : "") + "{\"prompt\": " + ids(prompts[pi]) +
                ", \"trunk_next\": " + std::to_string(r.trunk_next) +
                ", \"drafted\": " + ids(r.drafted) +
                ", \"mtp_logits_fnv\": [" + r.fnvs + "], \"chain\": \"" + hex(r.chain) + "\"}";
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
    json += "]}}\n";
    fputs(json.c_str(), stdout);

    llama_model_free(model);
    return 0;
}
