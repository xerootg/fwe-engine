#!/usr/bin/env bash
# Real-weight parity of GLM-5.3-Flash: the fork's CPU build against fwe on one GGUF.
#
# usage: tools/glm5-ref/real_weights.sh [--golden GOLDEN_JSON] FORK_DIR FWE_BIN MODEL OUTDIR THREADS
#          [FIXTURE ...]
#   FORK_DIR    a fork checkout at FORK_COMMIT below, built with build_fork.sh into
#               FORK_DIR/build-cpu
#   FWE_BIN     the fwe binary
#   MODEL       a glm5-next GGUF: one file, or the first shard of a split model; both sides map it
#               where it lies, nothing is copied
#   OUTDIR      receives opdump (built here when missing), one directory per run with the raw
#               outputs, and summary.txt (appended to: one line per prompt per run)
#   THREADS     thread count of both sides
#   FIXTURE     a token-id file in opdump's PROMPTS format (one prompt per line, `#` starts a
#               comment); default: real_weights_256.txt and real_weights_2k.txt beside this script
#   --golden    every opdump document must equal GOLDEN_JSON without its "fork" block
#               (crates/glm5-fixture/data/golden.json): the proof of this harness on the tiny GGUF
# Per fixture, N_GEN = --max-tokens = 64 and THREADS threads on both sides:
#   opdump MODEL FIXTURE 64 THREADS --observe
#   fwe generate MODEL --prompt-ids <prompt> --max-tokens 64 --threads THREADS
#       --max-seq-len <prompt + 80> --ignore-eos --logits-fnv --print-ids --mmap-release-after-use
# (opdump once per fixture, each prompt in its own context; fwe once per prompt; opdump gives its
# context 16 cells past the last generated token, fwe the same room). compare_logits.py compares
# every fwe log with the opdump document; its report is kept and its verdict ends the summary line.
# Exit status 0 when every prompt passes and the goldens equal, 1 otherwise. A failing opdump or
# fwe process stops the run. On a real model a run takes long: start it detached, output in a file.
set -euo pipefail
FORK_COMMIT=028082ef8
n_gen=64
here=$(cd "$(dirname "$0")" && pwd)
usage="usage: $0 [--golden GOLDEN_JSON] FORK_DIR FWE_BIN MODEL OUTDIR THREADS [FIXTURE ...]"

golden=
if [[ ${1:-} == --golden ]]; then
    (( $# >= 2 )) || { echo "$usage" >&2; exit 2; }
    golden=$2
    shift 2
fi
(( $# >= 5 )) || { echo "$usage" >&2; exit 2; }
threads=$5
[[ $threads =~ ^[1-9][0-9]*$ ]] || { echo "THREADS must be a positive integer" >&2; exit 2; }
if (( $# > 5 )); then
    fixtures=("${@:6}")
else
    fixtures=("$here/real_weights_256.txt" "$here/real_weights_2k.txt")
fi

abspath() { echo "$(cd -- "$(dirname -- "$1")" && pwd -P)/$(basename -- "$1")"; }
fork=$(cd -- "$1" && pwd -P)
if [[ $2 == */* ]]; then fwe=$(abspath "$2"); else fwe=$(command -v -- "$2"); fi
model=$(abspath "$3")
mkdir -p -- "$4"
out=$(cd -- "$4" && pwd -P)
golden=${golden:+$(abspath "$golden")}
[[ -x $fwe ]] || { echo "$2 is not an executable" >&2; exit 1; }
[[ -f $model ]] || { echo "no model $3" >&2; exit 1; }
[[ ! $golden || -f $golden ]] || { echo "no golden $golden" >&2; exit 1; }

commit=$(git -C "$fork" rev-parse HEAD)
[[ $commit == "$FORK_COMMIT"* ]] || {
    echo "fork is at $commit, the parity target is $FORK_COMMIT" >&2
    exit 1
}
git -C "$fork" diff --quiet HEAD || { echo "fork tree has uncommitted changes" >&2; exit 1; }
[[ -d $fork/build-cpu/bin ]] || {
    echo "no CPU build in $fork/build-cpu; run build_fork.sh" >&2
    exit 1
}

if [[ ! -x $out/opdump ]]; then
    g++ -O2 -std=c++17 -Wno-deprecated-declarations -I "$fork/include" -I "$fork/ggml/include" \
        "$here/opdump.cpp" -o "$out/opdump" -L "$fork/build-cpu/bin" \
        -Wl,-rpath,"$fork/build-cpu/bin" -lllama -lggml -lggml-base
fi

# one directory per run: an earlier run's outputs are never overwritten
run=$out/$(date -u +%Y%m%dT%H%M%SZ)-t$threads
mkdir -- "$run"

seconds() { awk -v ns=$(( $2 - $1 )) 'BEGIN { printf "%.2f", ns / 1e9 }'; }
summary() { echo "$*" | tee -a "$out/summary.txt"; }
summary "# $(date -u +%FT%TZ) fork=$commit arch=$(uname -m) model=$model fwe=$fwe dir=$run"

failed=0
for fixture in "${fixtures[@]}"; do
    fixture=$(abspath "$fixture")
    name=$(basename -- "$fixture" .txt)
    mapfile -t prompts < <(grep -v -e '^$' -e '^#' -- "$fixture")
    [[ ${#prompts[@]} -gt 0 ]] || { echo "$fixture has no prompt" >&2; exit 1; }
    compare="$here/compare_logits.py"

    t0=$(date +%s%N)
    "$out/opdump" "$model" "$fixture" "$n_gen" "$threads" --observe \
        > "$run/$name.fork.json" 2> "$run/$name.fork.log"
    fork_s=$(seconds "$t0" "$(date +%s%N)")

    golden_state=unchecked
    if [[ $golden ]]; then
        golden_state=DIFFER
        if python3 - "$golden" "$run/$name.fork.json" <<'PY'
import json, sys
gold, run = (json.load(open(p)) for p in sys.argv[1:])
gold.pop("fork", None)
differ = sorted(k for k in set(gold) | set(run) if gold.get(k) != run.get(k))
state = "equal" if not differ else "differs in " + ", ".join(differ)
print(f"{sys.argv[2]} against {sys.argv[1]}: {state}")
sys.exit(0 if not differ else 1)
PY
        then golden_state=EQUAL; fi
    fi

    for i in "${!prompts[@]}"; do
        ids=${prompts[i]}
        base=$run/$name.p$i
        t0=$(date +%s%N)
        "$fwe" generate "$model" --prompt-ids "$ids" --max-tokens "$n_gen" --threads "$threads" \
            --max-seq-len $(( $(wc -w <<< "$ids") + n_gen + 16 )) --ignore-eos --logits-fnv \
            --print-ids --mmap-release-after-use > "$base.fwe.out" 2> "$base.fwe.log"
        fwe_s=$(seconds "$t0" "$(date +%s%N)")

        status=0
        python3 "$compare" "$run/$name.fork.json" "$base.fwe.log" > "$base.compare.txt" || status=$?
        cat -- "$base.compare.txt"
        verdict=$(tail -n 1 -- "$base.compare.txt")
        error="result=ERROR steps=0 fork_chain=- fwe_chain=-"
        case $status in
            0) [[ $verdict == "result=PASS "* ]] || verdict=$error ;;
            1) [[ $verdict == "result=FAIL "* ]] || verdict=$error ;;
            *) verdict=$error ;;
        esac
        summary "fixture=$name prompt=$i threads=$threads golden=$golden_state $verdict" \
            "fork_s=$fork_s fwe_s=$fwe_s dir=$run"
        [[ $verdict == "result=PASS "* && $golden_state != DIFFER ]] || failed=1
    done
done
exit "$failed"
