#!/usr/bin/env bash
# Dumps named graph tensors of the tiny GGUF from the fork's CPU build, for the component tests.
#
# usage: tools/glm5-ref/dump_ops.sh FORK_DIR OUT_DIR NAMES [SEQS [TOKENS]]
#   FORK_DIR  a fork checkout at FORK_COMMIT, built with build_fork.sh into FORK_DIR/build-cpu
#   OUT_DIR   receives tiny.gguf, opdump, prompt.txt, golden.jsonl (opdump's documents, one per
#             prompt a line) and the dumps: p0-s<step>-<name>[.<k>].bin and manifest.tsv as
#             opdump.cpp describes
#   NAMES     comma-separated graph tensor names, for example hc_mixes-0,hc_comb-0
#   SEQS      parallel sequences (default 1)
#   TOKENS    prompt length of sequence 0 (default 3; more than 3 only with one sequence)
# Decodes the first TOKENS tokens of the first gold prompt that has that many as one batch (step 0),
# then two greedy tokens one at a time (steps 1 and 2), on one thread. With SEQS > 1 that prompt is
# sequence 0 and sequence s >= 1 is tokens 3s-3 to 3s-1 of the second gold prompt; all sequences
# share each batch (opdump --seqs), so a tensor's last dimension or its token columns run over the
# sequences.
set -euo pipefail
fork=$(cd "$1" && pwd); mkdir -p "$2"; out=$(cd "$2" && pwd); names=$3; seqs=${4:-1}; tokens=${5:-3}
here=$(cd "$(dirname "$0")" && pwd)
. "$here/fork_commit.sh"
[[ $seqs =~ ^[1-9][0-9]*$ && $tokens =~ ^[1-9][0-9]*$ ]] ||
    { echo "SEQS and TOKENS must be positive integers" >&2; exit 1; }
(( tokens == 3 || seqs == 1 )) || { echo "TOKENS other than 3 needs one sequence" >&2; exit 1; }
head=$(git -C "$fork" rev-parse HEAD)
[[ $head == "$FORK_COMMIT"* ]] || { echo "fork is at $head, the dumps need $FORK_COMMIT" >&2; exit 1; }
cd "$here/../.."
cargo run -q --release -p fwe-glm5-fixture --bin fwe-glm5-tiny "$out/tiny.gguf"
g++ -O2 -std=c++17 -Wno-deprecated-declarations -I "$fork/include" -I "$fork/ggml/include" \
    "$here/opdump.cpp" -o "$out/opdump" -L "$fork/build-cpu/bin" -Wl,-rpath,"$fork/build-cpu/bin" \
    -lllama -lggml -lggml-base
grep -v "^#" "$here/prompts.txt" | awk -v n="$seqs" -v t="$tokens" '
    !done && NF >= t { line = $1; for (i = 2; i <= t; ++i) line = line " " $i; print line; done = 1 }
    NR == 2 && n > 1 { for (s = 1; s < n; ++s) print $(3*s-2), $(3*s-1), $(3*s) }' > "$out/prompt.txt"
[[ -s "$out/prompt.txt" ]] || { echo "no gold prompt has $tokens tokens" >&2; exit 1; }
[[ $(wc -l < "$out/prompt.txt") == "$seqs" ]] || { echo "cannot make $seqs sequences" >&2; exit 1; }
flags=(--observe); (( seqs > 1 )) && flags+=(--seqs)
"$out/opdump" "$out/tiny.gguf" "$out/prompt.txt" 2 1 "${flags[@]}" --dump "$names" --out "$out" \
    > "$out/golden.jsonl" 2> "$out/opdump.log"
