#!/usr/bin/env bash
# Regenerates crates/formats/tests/data/synthetic.trace and bank-replay.gold from the fork's planner.
#
# usage: tools/bank-ref/make_golds.sh FORK_DIR
# The slot counts below are what BankGeometry::plan gives the test's groups (65536, 131072 and
# 196608 payload bytes per expert for layers 0-3, 4 and 5; 4 KiB slot alignment); the test checks
# them, so a sizing change fails there before the golds are trusted.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data="$here/../../crates/formats/tests/data"
tmp=$(mktemp -d)
python3 "$here/make_synthetic_trace.py" "$data/synthetic.trace"
run() { "$here/run_fork_bank.sh" "$1" "$tmp" "$data/synthetic.trace" "$2" 16 4 6 20000 "${@:4}"; }
{
    echo "# policy bank_mib decode_selected decode_hits decode_fills prompt_selected prompt_hits digest"
    for policy in lfu:50 lru:2 lru:0; do
        run "$1" "$policy" 5 0-3:34 4:7 5:7 | awk -v p="$policy" '
            /^decode:/ { ds = $2; dh = $4; df = $6 }
            /^prompt:/ { ps = $2; ph = $4 }
            /^replay digest/ { d = $3 }
            END { print p, 5, ds, dh, df, ps, ph, d }'
    done
    # 27 slots for four layers: LFU runs out of unprotected slots; the fork's plan fails at this layer
    failed=$(run "$1" lfu:50 4 0-3:27 4:6 5:6 2>&1 >/dev/null || true)
    echo "lfu:50 4 fails ${failed##* }"
} > "$data/bank-replay.gold"
rm -rf "$tmp"
cat "$data/bank-replay.gold"
