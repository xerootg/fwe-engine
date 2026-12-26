#!/usr/bin/env bash
# Builds opdump against a CPU build of the llama.cpp fork and makes the tiny-GGUF golds.
#
# usage: tools/glm5-ref/run_fork.sh FORK_DIR OUT_DIR [THREADS]
#   FORK_DIR  a fork checkout at FORK_COMMIT below, built with build_fork.sh into FORK_DIR/build-cpu
#   OUT_DIR   receives tiny.gguf, opdump, golden-{1,N,observed}.jsonl (opdump's documents, one per
#             prompt a line), golden-{1,N,observed}.json (each gathered into one document) and
#             golden.json, quantdump and ggml_dots.txt (ggml_dots.<arch>.txt off aarch64)
#   THREADS   the second thread count (default 16)
# Fails unless the fork is at FORK_COMMIT, unless the golds at 1 and THREADS threads, and with the eval
# callback on, are byte-identical, and unless the tie detector found no ties.
set -euo pipefail
fork=$(cd "$1" && pwd); mkdir -p "$2"; out=$(cd "$2" && pwd); threads=${3:-16}
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fork_commit.sh"
head=$(git -C "$fork" rev-parse HEAD)
[[ $head == "$FORK_COMMIT"* ]] || { echo "fork is at $head, the golds need $FORK_COMMIT" >&2; exit 1; }
git -C "$fork" diff --quiet HEAD || { echo "fork tree has uncommitted changes" >&2; exit 1; }
flags=$(grep -E '^(CMAKE_BUILD_TYPE|GGML_(CUDA|NATIVE|CPU_ARM_ARCH|AVX|AVX2|AVX512|FMA|F16C|BMI2|CPU_REPACK|LLAMAFILE|OPENMP)):' \
    "$fork/build-cpu/CMakeCache.txt" | sort)
# the x86 options keep their defaults in an aarch64 cache but do nothing there, and the converse
if [ "$(uname -m)" = aarch64 ]; then flags=$(grep -vE 'GGML_(AVX|FMA|F16C|BMI2)' <<< "$flags"); else flags=$(grep -v ARM_ARCH <<< "$flags"); fi
flags=$(tr '\n' ' ' <<< "$flags")
cd "$here/../.."
: > "$out/opdump.log"
cargo run -q --release -p fwe-glm5-fixture --bin fwe-glm5-tiny "$out/tiny.gguf"
g++ -O2 -std=c++17 -Wno-deprecated-declarations -I "$fork/include" -I "$fork/ggml/include" \
    "$here/opdump.cpp" -o "$out/opdump" -L "$fork/build-cpu/bin" -Wl,-rpath,"$fork/build-cpu/bin" \
    -lllama -lggml -lggml-base
# fwe's reference dot is the NEON order: only an aarch64 build writes ggml_dots.txt
dots=ggml_dots.txt
[ "$(uname -m)" = aarch64 ] || dots=ggml_dots.$(uname -m).txt
g++ -O2 -std=c++17 -I "$fork/ggml/include" "$here/quantdump.cpp" -o "$out/quantdump" \
    -L "$fork/build-cpu/bin" -Wl,-rpath,"$fork/build-cpu/bin" -lggml -lggml-base -lggml-cpu
{
    echo "# ggml dequantization and vec_dot golds for the tiny GGUF, from tools/glm5-ref/quantdump.cpp"
    echo "# fork $FORK_COMMIT, $(uname -m) CPU build (flags as in golden.json); line format in quantdump.cpp"
    "$out/quantdump" "$out/tiny.gguf"
} > "$out/$dots"
run() { "$out/opdump" "$out/tiny.gguf" "$here/prompts.txt" 64 "$@" 2>>"$out/opdump.log"; }
run 1 > "$out/golden-1.jsonl"
run "$threads" > "$out/golden-N.jsonl"
run "$threads" --observe > "$out/golden-observed.jsonl"
for n in 1 N observed; do
    python3 "$here/compare_logits.py" --aggregate "$out/golden-$n.jsonl" > "$out/golden-$n.json"
done
python3 - "$out" "$FORK_COMMIT" "$(uname -m)" "$flags" <<'PY'
import json, sys
out, commit, arch, flags = sys.argv[1:]
one, many, obs = (json.load(open(f"{out}/golden-{n}.json")) for n in ("1", "N", "observed"))
ties = obs.pop("ties")
for g in (one, many):
    assert not g.pop("ties")["found"], "greedy steps with a non-unique largest logit"
assert one == many, "golds differ between 1 thread and N threads"
assert one == obs, "golds change when the eval callback observes the graph"
assert not ties["found"], f"ties: {ties['found']}"
obs = {"fork": {"commit": commit, "arch": arch, "flags": flags.strip()}, **obs, "ties": ties}
with open(f"{out}/golden.json", "w") as f:
    json.dump(obs, f, indent=1)
    f.write("\n")
print("golden.json: thread-count and observer invariant, zero ties;",
      ties["router_columns_checked"], "router and", ties["indexer_columns_checked"], "indexer columns checked")
PY
