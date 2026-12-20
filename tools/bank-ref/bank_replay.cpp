// Replays a routing trace through the fork's own MoE cache planner (moe_cache_lru from
// src/llama-moe-cache.cpp, cut out of the pinned fork by run_fork_bank.sh into moe_cache_lru.inc)
// and prints the same report and digest as `fwe bench-bank`.
//
// usage: bank_replay TRACE lfu:HALF_LIFE|lru:SECOND_CHANCE N_EXPERT N_USED N_LAYER MAX_IDS LAYERS:N_SLOTS...
//   LAYERS is a comma list of layers and ranges; N_SLOTS is the group's slot count as `fwe bench-bank`
//   prints it (`0` for an uncached group whose budget fits fewer than N_USED slots).
//
// What the harness adds around the planner, each as the fork does it:
// - protect_layer: llama-moe-cache.cpp impl::protect_layer (the last four distinct layers looked up and
//   their selected keys; keys are recorded only under LFU), called by every hook before its fill.
// - kinds 0 and 1 plan with promote = n_ids <= 32 * n_used (fill_decode; the split path's fill_early
//   always promotes and never sees more than 64 ids); kind 2 protects and looks up (fill_bank);
//   kind 3 only looks up (the staged prefill reads into staging and never enters the hook).
// - the trace reader skips torn records with the rule in fwe's routing_trace.rs.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define GGML_ASSERT(x) do { if (!(x)) { fprintf(stderr, "GGML_ASSERT(%s) failed at line %d\n", #x, __LINE__); abort(); } } while (0)

#include "moe_cache_lru.inc"

static std::vector<uint8_t> data;
static int32_t n_layer_lim, n_expert_lim, max_ids_lim;

static int32_t i32_at(size_t o) { int32_t v; memcpy(&v, &data[o], 4); return v; }

static bool header_ok(size_t o, int32_t & l, int32_t & k, int32_t & kind) {
    if (data.size() - o < 12) return false;
    l = i32_at(o); k = i32_at(o + 4); kind = i32_at(o + 8);
    // only a staged batch (kind 3) can select nothing
    return l >= 0 && l < n_layer_lim && k >= 0 && k <= max_ids_lim && kind >= 0 && kind <= 3 && (k > 0 || kind == 3);
}

static bool record_ok(size_t o, size_t & end) {
    int32_t l, k, kind;
    if (!header_ok(o, l, k, kind)) return false;
    end = o + 12 + 4 * (size_t) k;
    if (end > data.size()) return false;
    int32_t a, b, c;
    if (data.size() - end >= 12 && !header_ok(end, a, b, c)) return false;
    for (int32_t i = 0; i < k; ++i) {
        const int32_t x = i32_at(o + 12 + 4 * (size_t) i);
        if (x < 0 || x >= n_expert_lim) return false;
    }
    return true;
}

static uint64_t fnv(uint64_t h, uint32_t v) {
    for (int i = 0; i < 4; ++i) { h = (h ^ ((v >> (8 * i)) & 0xff)) * 0x100000001b3ULL; }
    return h;
}

// impl::protect_layer
static int32_t protected_il[4] = { -1, -1, -1, -1 };
static std::vector<int32_t> protected_keys[4];
static size_t protected_lengths[4] = {};
static int protected_pos = 0;
static bool lfu = false;

static void protect_layer(int32_t il, const int32_t * ids, size_t n_ids) {
    int pos = protected_pos;
    bool found = false;
    for (int i = 0; i < 4; ++i) {
        if (protected_il[i] == il) { pos = i; found = true; break; }
    }
    if (!found) {
        protected_il[pos] = il;
        protected_lengths[pos] = 0;
        protected_pos = (protected_pos + 1) % 4;
    }
    if (!lfu) return;
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t key = il * n_expert_lim + ids[i];
        auto & keys = protected_keys[pos];
        size_t & length = protected_lengths[pos];
        if (std::find(keys.begin(), keys.begin() + length, key) == keys.begin() + length) {
            GGML_ASSERT(length < keys.size());
            keys[length++] = key;
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 8) { fprintf(stderr, "usage: see the header of bank_replay.cpp\n"); return 2; }
    FILE * f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END); data.resize(ftell(f)); fseek(f, 0, SEEK_SET);
    if (fread(data.data(), 1, data.size(), f) != data.size()) { perror("read"); return 1; }
    fclose(f);
    const std::string policy = argv[2];
    n_expert_lim = atoi(argv[3]);
    const int32_t n_used = atoi(argv[4]);
    n_layer_lim = atoi(argv[5]);
    max_ids_lim = atoi(argv[6]);
    lfu = policy.rfind("lfu:", 0) == 0;
    const unsigned long long knob = strtoull(policy.c_str() + 4, nullptr, 10);

    std::vector<moe_cache_lru> groups;
    std::vector<bool> group_cached;
    std::vector<int32_t> group_of(n_layer_lim, -1);
    std::vector<std::vector<int32_t>> maps(n_layer_lim);
    for (int a = 7; a < argc; ++a) {
        std::string spec = argv[a];
        const size_t colon = spec.find(':');
        const int32_t n_slots = atoi(spec.c_str() + colon + 1);
        groups.emplace_back();
        group_cached.push_back(n_slots > 0);
        if (n_slots > 0) {
            moe_cache_lru & g = groups.back();
            g.lfu = lfu;
            if (lfu) g.lfu_half_life = knob; else g.chance_max = (int32_t) knob;
            g.protected_layers = protected_il;
            g.protected_keys = protected_keys;
            g.protected_lengths = protected_lengths;
            g.init(n_layer_lim, n_expert_lim, n_slots);
        }
        std::string list = spec.substr(0, colon);
        size_t p = 0;
        while (p < list.size()) {
            size_t q = list.find(',', p); if (q == std::string::npos) q = list.size();
            const std::string part = list.substr(p, q - p);
            const size_t dash = part.find('-');
            const int32_t lo = atoi(part.c_str()), hi = dash == std::string::npos ? lo : atoi(part.c_str() + dash + 1);
            for (int32_t il = lo; il <= hi; ++il) { group_of[il] = (int32_t) groups.size() - 1; }
            p = q + 1;
        }
    }
    for (int32_t il = 0; il < n_layer_lim; ++il) {
        if (group_of[il] >= 0 && group_cached[group_of[il]]) {
            maps[il].assign(n_expert_lim, -1);
            groups[group_of[il]].slot_map[il] = maps[il].data();
        }
    }
    if (lfu) for (auto & keys : protected_keys) keys.assign(n_expert_lim, 0);

    uint64_t records[4] = {}, dsel = 0, dhit = 0, dfill = 0, psel = 0, phit = 0, gaps = 0, gap_bytes = 0;
    uint64_t h = 0xcbf29ce484222325ULL;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<uint32_t> seen(n_expert_lim, 0);
    uint32_t gen = 0;
    size_t off = 0;
    while (data.size() - off >= 12) {
        size_t end = 0;
        if (!record_ok(off, end)) {
            gaps++;
            size_t o = off + 4;
            while (data.size() >= o + 12 && !record_ok(o, end)) o += 4;
            o = std::min(o, data.size());
            gap_bytes += o - off;
            off = o;
            if (data.size() - off < 12) break;
        }
        const int32_t il = i32_at(off), n = i32_at(off + 4), kind = i32_at(off + 8);
        std::vector<int32_t> ids(n);
        memcpy(ids.data(), &data[off + 12], 4 * (size_t) n);
        off = end;
        if (group_of[il] < 0) { fprintf(stderr, "layer %d is in no group\n", il); return 1; }
        const int32_t ig = group_of[il];
        moe_cache_lru & g = groups[ig];
        records[kind]++;
        h = fnv(fnv(h, (uint32_t) il), (uint32_t) kind);
        if (!group_cached[ig]) {
            ++gen;
            uint32_t sel = 0;
            for (int32_t x : ids) {
                if (seen[x] != gen) { seen[x] = gen; sel++; }
            }
            if (kind == 0 || kind == 1) dsel += sel; else psel += sel;
            h = fnv(fnv(h, 0xffffffffU), sel);
        } else if (kind == 0 || kind == 1) {
            protect_layer(il, ids.data(), ids.size());
            size_t n_hit = 0;
            if (!g.plan(il, ids.data(), ids.size(), fills, n_hit, ids.size() <= (size_t) 32 * n_used)) {
                const uint64_t index = records[0] + records[1] + records[2] + records[3] - 1;
                fprintf(stderr, "plan failed at record %llu layer %d\n", (unsigned long long) index, il); return 1;
            }
            dsel += g.uniq.size(); dhit += n_hit; dfill += fills.size();
            h = fnv(fnv(h, (uint32_t) n_hit), (uint32_t) fills.size());
            for (const auto & fl : fills) h = fnv(fnv(h, (uint32_t) fl.expert), (uint32_t) fl.slot);
        } else {
            if (kind == 2) protect_layer(il, ids.data(), ids.size());
            ++gen;
            uint32_t sel = 0, hit = 0;
            for (int32_t x : ids) {
                if (seen[x] != gen) { seen[x] = gen; sel++; hit += g.slot_map[il][x] >= 0; }
            }
            psel += sel; phit += hit;
            h = fnv(fnv(h, sel), hit);
        }
    }
    printf("records: %llu decode, %llu decode columns, %llu prompt bank, %llu prompt staged\n",
        (unsigned long long) records[0], (unsigned long long) records[1], (unsigned long long) records[2], (unsigned long long) records[3]);
    printf("torn records skipped: %llu (%llu bytes), trailing bytes %zu\n",
        (unsigned long long) gaps, (unsigned long long) gap_bytes, data.size() - off);
    printf("decode: %llu selected, %llu hits, %llu fills, hit rate %.3f %%\n", (unsigned long long) dsel,
        (unsigned long long) dhit, (unsigned long long) dfill, dsel ? 100.0 * dhit / dsel : 0.0);
    printf("prompt: %llu selected, %llu resident\n", (unsigned long long) psel, (unsigned long long) phit);
    printf("replay digest %016llx\n", (unsigned long long) h);
    return 0;
}
