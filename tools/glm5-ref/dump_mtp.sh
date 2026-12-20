#!/usr/bin/env bash
# Dumps NextN (graph_mtp) intermediate tensors and 3-step chained draft golds on the tiny GGUF from
# the fork's CPU build, verifying 1-thread == THREADS equality, batched == single-token MTP KV
# catch-up equality, and zero router/indexer/argmax ties.
#
# usage: tools/glm5-ref/dump_mtp.sh FORK_DIR OUT_DIR [THREADS]
set -euo pipefail
FORK_COMMIT=028082ef8
fork=$(cd "$1" && pwd); mkdir -p "$2"; out=$(cd "$2" && pwd); threads=${3:-16}
here=$(cd "$(dirname "$0")" && pwd)
head=$(git -C "$fork" rev-parse HEAD)
[[ $head == "$FORK_COMMIT"* ]] || { echo "fork is at $head, the dumps need $FORK_COMMIT" >&2; exit 1; }

cd "$here/../.."
cargo run -q --release -p fwe-glm5-fixture --bin fwe-glm5-tiny "$out/tiny.gguf"
g++ -O2 -std=c++17 -Wno-deprecated-declarations -I "$fork/include" -I "$fork/ggml/include" \
    "$here/mtpdump.cpp" -o "$out/mtpdump" -L "$fork/build-cpu/bin" -Wl,-rpath,"$fork/build-cpu/bin" \
    -lllama -lggml -lggml-base

# Build 4 prompt lengths exercising pool-boundary alignment: 1 (auto-seed at pos 0), 4 (exact pool
# close), 5 (1 open tail after pool close), and 37 (second gold prompt, 9 pools + 1 tail).
awk '
    !/^#/ && NF >= 5 && !got5 {
        print $1;
        print $1, $2, $3, $4;
        print $1, $2, $3, $4, $5;
        got5 = 1;
        next
    }
    !/^#/ && NF == 37 && !got37 {
        print $0;
        got37 = 1
    }
' "$here/prompts.txt" > "$out/mtp_prompts.txt"

names="mtp_tok_embd-45,mtp_enorm-45,mtp_hnorm-45,mtp_eh_proj-45,mtp_attn_norm-45,mtp_attn_out-45,mtp_ffn_inp-45,mtp_ffn_norm-45,mtp_ffn_out-45,mtp_post_ffn-45,mtp_shared_head_norm,result_output"

"$out/mtpdump" "$out/tiny.gguf" "$out/mtp_prompts.txt" 3 1 --observe --check-sync \
    --dump "$names" --out "$out" > "$out/mtp_golden.json" 2> "$out/mtpdump.log"
"$out/mtpdump" "$out/tiny.gguf" "$out/mtp_prompts.txt" 3 "$threads" \
    > "$out/mtp_golden_mt.json" 2>> "$out/mtpdump.log"

python3 - "$out/mtp_golden.json" "$out/mtp_golden_mt.json" <<'PY'
import json, sys
single = json.load(open(sys.argv[1]))
multi = json.load(open(sys.argv[2]))
assert single["ties"]["found"] == [], f"unexpected MTP ties: {single['ties']}"
assert single["prompts"] == multi["prompts"], "1-thread vs multi-thread MTP gold mismatch"
PY
