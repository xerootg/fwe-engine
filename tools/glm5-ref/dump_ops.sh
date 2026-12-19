#!/usr/bin/env bash
# Dumps named graph tensors of the tiny GGUF from the fork's CPU build, for the component tests.
#
# usage: tools/glm5-ref/dump_ops.sh FORK_DIR OUT_DIR NAMES
#   FORK_DIR  a fork checkout at FORK_COMMIT, built with build_fork.sh into FORK_DIR/build-cpu
#   OUT_DIR   receives tiny.gguf, opdump, prompt.txt and the dumps: p0-s<step>-<name>[.<k>].bin and
#             manifest.tsv as opdump.cpp describes
#   NAMES     comma-separated graph tensor names, for example hc_mixes-0,hc_comb-0
# Decodes the first three tokens of the first gold prompt as one batch (step 0), then two greedy
# tokens one at a time (steps 1 and 2), on one thread.
set -euo pipefail
FORK_COMMIT=028082ef8
fork=$(cd "$1" && pwd); mkdir -p "$2"; out=$(cd "$2" && pwd); names=$3
here=$(cd "$(dirname "$0")" && pwd)
head=$(git -C "$fork" rev-parse HEAD)
[[ $head == "$FORK_COMMIT"* ]] || { echo "fork is at $head, the dumps need $FORK_COMMIT" >&2; exit 1; }
cd "$here/../.."
cargo run -q --release -p fwe-glm5-fixture --bin fwe-glm5-tiny "$out/tiny.gguf"
g++ -O2 -std=c++17 -Wno-deprecated-declarations -I "$fork/include" -I "$fork/ggml/include" \
    "$here/opdump.cpp" -o "$out/opdump" -L "$fork/build-cpu/bin" -Wl,-rpath,"$fork/build-cpu/bin" \
    -lllama -lggml -lggml-base
grep -v "^#" "$here/prompts.txt" | head -n 1 | cut -d" " -f1-3 > "$out/prompt.txt"
"$out/opdump" "$out/tiny.gguf" "$out/prompt.txt" 2 1 --observe --dump "$names" --out "$out" \
    > "$out/golden.json" 2> "$out/opdump.log"
