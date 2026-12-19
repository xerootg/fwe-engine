#!/usr/bin/env bash
# Builds bank_replay around the fork's own moe_cache_lru and replays a routing trace through it.
#
# usage: tools/bank-ref/run_fork_bank.sh FORK_DIR OUT_DIR TRACE POLICY N_EXPERT N_USED N_LAYER MAX_IDS LAYERS:N_SLOTS...
#   FORK_DIR  a fork checkout at FORK_COMMIT below (only src/llama-moe-cache.cpp is read)
#   OUT_DIR   receives moe_cache_lru.inc (the struct, cut verbatim) and the bank_replay binary
#   the rest  as in bank_replay.cpp's header
set -euo pipefail
FORK_COMMIT=028082ef8
fork=$(cd "$1" && pwd); mkdir -p "$2"; out=$(cd "$2" && pwd); shift 2
here=$(cd "$(dirname "$0")" && pwd)
head=$(git -C "$fork" rev-parse HEAD)
[[ $head == "$FORK_COMMIT"* ]] || { echo "fork is at $head, the replay needs $FORK_COMMIT" >&2; exit 1; }
git -C "$fork" diff --quiet HEAD -- src/llama-moe-cache.cpp || { echo "fork's llama-moe-cache.cpp has uncommitted changes" >&2; exit 1; }
# the struct from its first line to the first closing brace at column 0 after it
awk '/^struct moe_cache_lru \{/ { on = 1 } on { print } on && /^\};/ { exit }' \
    "$fork/src/llama-moe-cache.cpp" > "$out/moe_cache_lru.inc"
grep -q '^};' "$out/moe_cache_lru.inc" || { echo "moe_cache_lru not found in the fork" >&2; exit 1; }
g++ -O2 -std=c++17 -I "$out" "$here/bank_replay.cpp" -o "$out/bank_replay"
"$out/bank_replay" "$@"
