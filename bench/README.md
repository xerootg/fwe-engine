# fwe-engine benchmark suite

A small, fixed set of `fwe generate` runs, so speed and correctness can be compared over
time and across hardware paths (GPU only, GPU + FPGA, later Qwen4 + FPGA).

## Workloads

| name | prompt | generated | what it shows |
|---|---|---|---|
| `chat` | `prompts/chat.txt`, ~300 tokens, ChatML, no thinking | 256 | interactive decode speed |
| `prefill` | `prompts/prefill.txt`, 1,768 tokens (the first 6,400 bytes of `long.txt`, an unfinished user turn) | 64 | prefill speed on a mid-length prompt; byte-identical to the 2026-12-18 find-the-win prompt |
| `medium` | `prompts/medium.txt`, ~3.4k tokens (fixed Rust source corpus), ChatML | 128 | prefill and decode past the sparse QSA threshold |
| `long` | `prompts/long.txt`, ~30k tokens (fixed Rust source corpus), ChatML | 128 | prefill speed and decode at long context |

All four are greedy (`fwe generate` takes the argmax), so the generated ids are deterministic
for a given engine, model and config. The ids are hashed (sha256 over one decimal id per
line) to catch correctness changes: a different hash after a "pure speed" change is a bug
until explained.

`prompts/` is checked in. `make_prompts.py` rebuilds it bit-for-bit from a fixed commit
(`python3 bench/make_prompts.py --check` exits 0 when the files match).

## Configs

`python3 bench/fwe_bench.py list` prints them. All use the production `fwe serve` flags:
`--threads 16 --max-seq-len 32768 --kv q8_0 --use-mtp --spec-ngram 6 --spec-draft-max 1`,
run under `taskset -c 0-15`.

| config | model variable | extra flags |
|---|---|---|
| `q38-gpu` | `FWE_MODEL_Q38` | `--gpu-vram-mib 5250` |
| `q38-gpu-fpga` | `FWE_MODEL_Q38` | `--gpu-vram-mib 5250 --fpga-dev $FWE_FPGA_DEV --fpga-cpu 16 --fpga-max-k 4 --fpga-share 0.10` |
| `q38-gpu-fpga08`, `q38-gpu-fpga10`, `q38-gpu-fpga12`, `q38-gpu-fpga14` | `FWE_MODEL_Q38` | as `q38-gpu-fpga` with `--fpga-share 0.08`, `0.10`, `0.12`, `0.14` (the decode share sweep) |
| `q38-gpu-fpga12-noprefill` | `FWE_MODEL_Q38` | as `q38-gpu-fpga12` plus `--no-fpga-prefill`: the card idles during prefill, so the pair isolates the prefill tiling at one share |
| `q4-ud`, `q4-hw` | `FWE_MODEL_Q4_UD`, `FWE_MODEL_Q4_HW` | `--gpu-vram-mib 5000` (CUDA QSA) |
| `q4-ud-hostqsa`, `q4-hw-hostqsa` | same | `--gpu-vram-mib 5000 --no-cuda-qsa` |
| `q4-hw-fpga` | `FWE_MODEL_Q4_HW` | `--gpu-vram-mib 5000 --fpga-dev $FWE_FPGA_DEV --fpga-cpu 16 --fpga-max-k 4 --fpga-share 0.06` (share of each routed expert's gate and up rows) |
| `q4-hw-fpga04` | `FWE_MODEL_Q4_HW` | as `q4-hw-fpga` with `--fpga-share 0.04` |
| `q4-hw-cpu` | `FWE_MODEL_Q4_HW` | no GPU placement (CPU-only) |
| `q4-hw-cpu-fpga`, `q4-hw-cpu-fpga04` | `FWE_MODEL_Q4_HW` | CPU-only plus the FPGA flags at share 0.06 and 0.04 |

## Running

Stop anything else using the GPU or FPGA first (the suite does not touch services).

```sh
export FWE_BIN=/usr/local/bin/fwe
export FWE_MODEL_Q38=/path/to/Qwen3.8-27B-cpuffn-IQ4_XS.fwe
export FWE_MODEL_Q4_UD=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
export FWE_MODEL_Q4_HW=/path/to/Qwen4-35B-A3B-FWE-IQ4XS-HW-00001-of-00003.gguf
OUT=/path/to/logs/$(date +%F)/bench

python3 bench/fwe_bench.py run --config q38-gpu --workload chat --reps 3 --out "$OUT"
python3 bench/fwe_bench.py run --config q4-ud   --workload long --reps 3 --out "$OUT"

# Speculative draft-depth sweep (overrides --spec-draft-max, keeps MTP and n-gram):
DRAFTS="1 2 3" python3 bench/fwe_bench.py run --config q38-gpu-fpga --workload chat --reps 3 --out "$OUT"

# Interleaved share sweep: one rep of every share per round, so drift hits all shares alike.
for rep in 1 2 3 4 5; do
  for cfg in q38-gpu q38-gpu-fpga08 q38-gpu-fpga10 q38-gpu-fpga12 q38-gpu-fpga14; do
    python3 bench/fwe_bench.py run --config $cfg --workload chat --reps 1 --first-rep $rep --out "$OUT"
  done
done
# Prefill A/B at one share, chat and prefill prompts:
for wl in chat prefill; do
  for cfg in q38-gpu q38-gpu-fpga12-noprefill q38-gpu-fpga12; do
    python3 bench/fwe_bench.py run --config $cfg --workload $wl --reps 3 --out "$OUT"
  done
done

python3 bench/fwe_bench.py summarize "$OUT" --engine <sha>   # markdown rows + CSV rows
```

`<sha>` is the engine commit the `fwe` binary was built from: run
`git rev-parse --short HEAD` in that engine checkout.

`run` exits non-zero if any run failed (non-zero exit, no decode stats, or an id count
that does not match the generated token count); the failing record's `error` says why.

Each run writes `<config>-<workload>[-d<depth>]-<rep>.log` (full `fwe` output with
`--print-ids --profile`), a `.cmd` file with the exact command line, and one JSON line in
`results.jsonl`. `summarize` re-parses the logs and prints, per config and workload, the
median and spread (half the min-max range, as % of the median) over the reps.

Recorded per run: prompt tokens, prefill and decode tok/s, decode ms/step (profiler
total), MTP and n-gram acceptance, mean columns per trunk verify pass (`mean K`), the
verify passes by accepted draft length (`accept_hist`, `mean_accepted`, `verify_passes`),
FPGA `fpga_split` and wait ms/step and `cpu_iq4xs` ms/step (Qwen3.8 decode profile; for
Qwen4 the `fpga_moe` calling-thread and wait ms/step land in the same fields, plus the
mean unique routed experts per grouped call as `moe_unique`), the Qwen3.8 prefill profile
as ms/token (`prefill_ms_per_token`, `prefill_cpu_iq4xs_ms`, `prefill_fpga_split_ms`,
`prefill_fpga_wait_ms`), the FPGA tiled-call and fault counts (`fpga_tiled_calls`,
`fpga_faults`; a fault means the host recomputed the card's rows, so the run is marked
failed), peak RSS (`wait4` `ru_maxrss`), peak GPU memory (total `nvidia-smi` used, sampled
once a second; `gpu_idle_mib` is the reading before start), and the ids sha256.

The `long` prompt is passed through argv, which Linux caps at 128 KiB for a single
argument; keep `prompts/long.txt` under that.

## Results

`results.md` keeps one dated row per config and workload, plus the draft-depth sweep;
`results.csv` has the same rows with full id hashes.
`summarize` prints every config and workload found in the log directory, so copy only
your config's rows, under a new dated heading at the bottom of `results.md` (and the
matching CSV rows at the bottom of `results.csv`). Never rewrite old rows.
