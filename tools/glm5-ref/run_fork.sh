#!/usr/bin/env bash
# Builds opdump against a CPU build of the llama.cpp fork and makes the tiny-GGUF golds.
#
# usage: tools/glm5-ref/run_fork.sh FORK_DIR OUT_DIR [THREADS]
#   FORK_DIR  a fork checkout at the pinned commit, built with build_fork.sh into FORK_DIR/build-cpu
#   OUT_DIR   receives tiny.gguf, opdump, golden-1.json, golden-N.json, golden-observed.json, golden.json
#   THREADS   the second thread count (default 16)
# Run from the repository root. Fails unless the golds at 1 and THREADS threads, and with the eval
# callback on, are byte-identical, and unless the tie detector found no ties.
set -euo pipefail
fork=$(cd "$1" && pwd); out=$2; threads=${3:-16}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
cargo run -q --release -p fwe-glm5-fixture --bin fwe-glm5-tiny "$out/tiny.gguf"
g++ -O2 -std=c++17 -Wno-deprecated-declarations -I "$fork/include" -I "$fork/ggml/include" \
    "$here/opdump.cpp" -o "$out/opdump" -L "$fork/build-cpu/bin" -Wl,-rpath,"$fork/build-cpu/bin" \
    -lllama -lggml -lggml-base
run() { "$out/opdump" "$out/tiny.gguf" "$here/prompts.txt" 64 "$@" 2>>"$out/opdump.log"; }
run 1 > "$out/golden-1.json"
run "$threads" > "$out/golden-N.json"
run "$threads" --observe > "$out/golden-observed.json"
python3 - "$out" <<'PY'
import json, sys
out = sys.argv[1]
one, many, obs = (json.load(open(f"{out}/golden-{n}.json")) for n in ("1", "N", "observed"))
ties = obs.pop("ties")
assert one == many, "golds differ between 1 thread and N threads"
assert one == obs, "golds change when the eval callback observes the graph"
assert not ties["found"], f"ties: {ties['found']}"
obs["ties"] = ties
json.dump(obs, open(f"{out}/golden.json", "w"), indent=1)
print("golden.json: thread-count and observer invariant, zero ties;",
      ties["router_columns_checked"], "router and", ties["indexer_columns_checked"], "indexer columns checked")
PY
