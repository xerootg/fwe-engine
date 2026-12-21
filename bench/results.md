# Benchmark results

One row per config and workload, newest at the bottom. Produced by
`python3 bench/fwe_bench.py summarize <log dir> --engine <sha>`; see `README.md` for the
workloads, configs and columns. Spread is half the min-max range over the reps, as % of
the median. `ids sha256` is the first 12 hex digits of the hash of the greedy ids (full
hashes in `results.csv`); rows with the same model, workload and hash produced identical
tokens.

## 2026-12-17 baseline (engine 9998565)

Machine: the 16-thread desktop with an RTX 3050 6 GB and the Kintex XCKU5P FPGA (K-column
bitstream, K_MAX 4). Binary built from main 9998565 with CUDA. Pinned `taskset -c 0-15`,
`--threads 16`; FPGA worker on CPU 16.

Notes:
- Qwen4 QSA mode: CUDA QSA (default) beats `--no-cuda-qsa` on both quants on `long`
  (UD: prefill 12.87 vs 10.77 tok/s, decode 8.98 vs 2.93; HW: 16.82 vs 13.57, 11.03 vs
  3.34). `q4-ud` and `q4-hw` are therefore the Qwen4 configs; the `-hostqsa` rows are
  the single A/B run. The first `q4-ud`/`q4-hw` `long` rep is the A/B run.
- The two QSA modes do not produce the same ids on `long`: they diverge at about token 33
  (UD) and 36 (HW). The floating-point accumulation order differs between the CUDA and
  host QSA paths; this is not verified as a bug.
- GPU-only and GPU+FPGA Qwen3.8 produce identical ids on both workloads (`b5d380bbe7e9`
  chat, `c11b57a0fab3` long).
- `long` is 30,497 tokens with both tokenizers.

| date | engine | model | config | workload | prompt tok | prefill tok/s | decode tok/s | ms/step | MTP | n-gram | peak RSS GiB | peak GPU MiB | ids sha256 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | 9998565 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu | chat | 293 | 11.55 ±6.7% | 5.90 ±3.6% | 169.4 | 107/132 | 8/8 | 9.75 | 5578 | `b5d380bbe7e9` | n=3 |
| 2026-12-17 | 9998565 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga | chat | 293 | 11.08 ±0.5% | 6.05 ±0.7% | 165.4 | 107/132 | 8/8 | 9.50 | 5578 | `b5d380bbe7e9` | n=3; FPGA 7.62 GB/s |
| 2026-12-17 | 9998565 | Qwen4-35B-A3B UD-Q4_K_XL | q4-ud | chat | 293 | 18.74 ±0.6% | 12.59 ±0.1% | 79.5 | 101/133 | 10/11 | 21.05 | 3452 | `acfae4b0b656` | n=3 |
| 2026-12-17 | 9998565 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 30.70 ±2.3% | 17.82 ±0.1% | 56.1 | 73/88 | 44/50 | 17.02 | 3512 | `7f01275c3c17` | n=3 |
| 2026-12-17 | 9998565 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu | long | 30497 | 5.75 ±0.5% | 2.88 ±0.5% | 347.2 | 57/70 | 0/0 | 10.41 | 5578 | `c11b57a0fab3` | n=3 |
| 2026-12-17 | 9998565 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga | long | 30497 | 5.90 ±0.6% | 2.98 ±0.3% | 336.1 | 57/70 | 0/0 | 10.41 | 5578 | `c11b57a0fab3` | n=3; FPGA 7.62 GB/s |
| 2026-12-17 | 9998565 | Qwen4-35B-A3B UD-Q4_K_XL | q4-ud | long | 30497 | 12.98 ±0.5% | 8.98 ±0.4% | 111.4 | 51/74 | 0/1 | 21.24 | 3452 | `d6b958b319e0` | n=3 |
| 2026-12-17 | 9998565 | Qwen4-35B-A3B UD-Q4_K_XL | q4-ud-hostqsa | long | 30497 | 10.77 n=1 | 2.93 n=1 | 341.0 | 51/73 | 1/1 | 21.57 | 3012 | `828c5af518be` | n=1 |
| 2026-12-17 | 9998565 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 16.82 ±0.2% | 11.01 ±0.3% | 90.8 | 51/66 | 4/5 | 17.22 | 3512 | `f27c6c7e02f2` | n=3 |
| 2026-12-17 | 9998565 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw-hostqsa | long | 30497 | 13.57 n=1 | 3.34 n=1 | 299.6 | 54/65 | 4/4 | 17.55 | 3072 | `e526171076dd` | n=1 |

### Speculative draft-depth sweep (`chat`, `--spec-draft-max` 1/2/3)

MTP and n-gram stay on as in production; `--fpga-max-k 4`, so a depth-3 verify (K=4) is
one FPGA job. `mean K/verify` is the mean number of columns per trunk verify pass (the
profiler has no per-K histogram). Qwen4 sweep is on `q4-hw`, the faster Qwen4 config;
chained MTP drafting works there. Greedy ids are identical across depths 1/2/3 for every
config (`b5d380bbe7e9` Qwen3.8 GPU and GPU+FPGA, `7f01275c3c17` Qwen4 HW).

| date | engine | config | workload | draft max | decode tok/s | MTP acc | n-gram acc | mean K/verify | ms/step | fpga_split ms | FPGA wait ms | cpu_iq4xs ms | ids sha256 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | 9998565 | q38-gpu | chat | 1 | 5.90 ±2.4% | 321/396 (81%) | 24/24 (100%) | 2.00 | 169.37 | 0.00 | 0.00 | 82.64 | `b5d380bbe7e9` | n=3 |
| 2026-12-17 | 9998565 | q38-gpu | chat | 2 | 5.48 ±0.9% | 429/576 (74%) | 30/30 (100%) | 2.64 | 182.53 | 0.00 | 0.00 | 85.94 | `b5d380bbe7e9` | n=3 |
| 2026-12-17 | 9998565 | q38-gpu | chat | 3 | 4.74 ±0.3% | 474/747 (63%) | 30/30 (100%) | 3.07 | 210.84 | 0.00 | 0.00 | 101.18 | `b5d380bbe7e9` | n=3 |
| 2026-12-17 | 9998565 | q38-gpu-fpga | chat | 1 | 6.04 ±0.2% | 321/396 (81%) | 24/24 (100%) | 2.00 | 165.59 | 79.37 | 2.05 | 0.00 | `b5d380bbe7e9` | n=3 |
| 2026-12-17 | 9998565 | q38-gpu-fpga | chat | 2 | 5.71 ±0.8% | 429/576 (74%) | 30/30 (100%) | 2.64 | 175.28 | 79.32 | 1.66 | 0.00 | `b5d380bbe7e9` | n=3 |
| 2026-12-17 | 9998565 | q38-gpu-fpga | chat | 3 | 4.90 ±0.6% | 474/747 (63%) | 30/30 (100%) | 3.07 | 203.94 | 94.32 | 1.56 | 0.00 | `b5d380bbe7e9` | n=3 |
| 2026-12-17 | 9998565 | q4-hw | chat | 1 | 17.78 ±0.6% | 219/264 (83%) | 132/150 (88%) | 2.00 | 56.26 | - | - | - | `7f01275c3c17` | n=3 |
| 2026-12-17 | 9998565 | q4-hw | chat | 2 | 16.98 ±0.5% | 288/390 (74%) | 177/210 (84%) | 2.74 | 58.91 | - | - | - | `7f01275c3c17` | n=3 |
| 2026-12-17 | 9998565 | q4-hw | chat | 3 | 15.11 ±0.4% | 327/525 (62%) | 183/234 (78%) | 3.48 | 66.20 | - | - | - | `7f01275c3c17` | n=3 |

## 2026-12-18 Qwen4 routed experts on the FPGA (engine 0bf34c2, quick check)

The binary was 0bf34c2 with the `bench-fpga-moe` change from the next commit; the model
code is the same.

Same machine and pinning. `q4-hw-fpga` puts the leading gate and up rows of every routed
expert of all 40 trunk layers on the FPGA (one descriptor-queue batch per layer and decode
call, `--fpga-max-k 4`). One rep per row, so these are a quick check, not a baseline: the
`q4-hw` reps of that day ranged from 17.65 to 17.77 tok/s.

| date | engine | config | share (rows of 512) | workload | decode tok/s | ms/step | moe_routed ms/step | fpga_moe ms (wait) | U | ids sha256 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | 0bf34c2 | q4-hw | - | chat | 17.65 | 56.67 | 13.47 | - | 13.1 | `7f01275c3c17` |
| 2026-12-18 | 0bf34c2 | q4-hw-fpga | 0.11 (56) | chat | 17.64 | 56.68 | 13.72 | 1.25 (1.06) | 13.1 | `7f01275c3c17` |
| 2026-12-18 | 0bf34c2 | q4-hw | - | chat | 17.77 | 56.28 | 13.16 | - | 13.1 | `7f01275c3c17` |
| 2026-12-18 | 0bf34c2 | q4-hw-fpga | 0.06 (28) | chat | 17.94 | 55.73 | 12.93 | 0.37 (0.24) | 13.1 | `7f01275c3c17` |

CPU-only (no `--gpu-vram-mib`), same chat prompt: ids identical with the FPGA off, at 0.09
and at 0.11; `moe_routed` 9.81 ms/step off, 11.29 at 0.09 (wait 1.30), 12.36 at 0.11
(wait 2.16).

Notes:
- `U` is the mean number of unique routed experts per grouped call (decode is almost all
  K=2 verify passes).
- From 0.09 up the FPGA finishes after the CPU rows, and the calling thread waits for it.
  The FPGA batch costs a fixed amount plus a cost for each job and column on top of the
  weight stream. `fwe bench-fpga-moe` (one layer, U=13, K=2, idle machine) measured it
  alone at 205 µs for 28 rows, 266 µs for 44 rows and 311 µs for 56 rows, against 278 µs
  for all gate/up rows on the CPU.
- At 0.06 the FPGA finishes in time, and decode was 1% faster in this single pair of runs.
  That is the same size as the spread between `q4-hw` runs.

## 2026-12-18 Qwen4 FPGA experts, five interleaved reps (engine cde0727)

Same machine and pinning. Five rounds; each round runs every config once, in the order of
the table, so drift hits all configs alike. `moe_routed` is the decode profile's routed
expert time; `fpga_moe` is the calling thread's time in submit, wait and merge.

| date | engine | config | share (rows of 512) | workload | decode tok/s | ms/step | moe_routed ms/step | fpga_moe ms (wait) | ids sha256 |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | cde0727 | q4-hw | - | chat | 17.81 ±0.4% | 56.14 | 13.17 (12.92-13.42) | - | `7f01275c3c17` |
| 2026-12-18 | cde0727 | q4-hw-fpga | 0.06 (28) | chat | 17.88 ±1.6% | 55.93 | 12.96 (12.94-14.35) | 0.34 (0.19) | `7f01275c3c17` |
| 2026-12-18 | cde0727 | q4-hw-fpga04 | 0.04 (20) | chat | 17.85 ±0.5% | 56.03 | 13.22 (13.11-13.27) | 0.35 (0.20) | `7f01275c3c17` |
| 2026-12-18 | cde0727 | q4-hw-cpu | - | chat | 4.64 ±2.9% | 215.68 | 10.03 (9.94-12.03) | - | `baf7dbc9b83f` |
| 2026-12-18 | cde0727 | q4-hw-cpu-fpga | 0.06 (28) | chat | 4.66 ±1.6% | 214.76 | 10.46 (10.31-12.03) | 0.64 (0.50) | `baf7dbc9b83f` |
| 2026-12-18 | cde0727 | q4-hw-cpu-fpga04 | 0.04 (20) | chat | 4.64 ±0.5% | 215.63 | 10.55 (10.35-10.88) | 0.60 (0.47) | `baf7dbc9b83f` |

Values are medians over n=5, with the min-max range in brackets.

Notes:
- Ids are identical with the FPGA on and off in each config. The CPU-only ids differ from
  the GPU ids, as the QSA paths differ (see the 2026-12-17 notes).
- GPU config at 0.06: decode 0.4% faster (0.21 ms/step), `moe_routed` 0.21 ms/step lower.
  Four of five FPGA reps (17.88-17.99 tok/s) beat the fastest `q4-hw` rep (17.85); the fifth
  (17.40) was the slowest run of all. The gain is real but at the edge of the noise.
- GPU config at 0.04: no gain.
- CPU-only: the FPGA is a loss in `moe_routed` (+0.43 ms/step at 0.06, +0.52 at 0.04). The
  calling thread waits about 0.5 ms/step for the FPGA, because the CPU rows finish sooner
  without the GPU. Decode tok/s does not move: GDN on the CPU dominates the step.
- The default share stays 0.06: it is the best measured share for the GPU config, which is
  the one that serves. CPU-only runs gain nothing from `--fpga-dev`.

## 2026-12-18 Qwen4 FPGA experts, share sweep (engine 0770941)

Same machine and pinning, GPU config, chat workload. Three rounds; each round runs every
config once in table order. The long workload was not run: the chat result is a clear
no-gain, so the box went back to serving.

| date | engine | config | share | decode tok/s (3 reps) | ms/step | moe_routed ms/step | FPGA wait ms/step | ids sha256 |
|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | 0770941 | q4-hw | - | 17.96, 17.78, 17.82 | 56.13 | 12.97-13.27 | - | `7f01275c3c17` |
| 2026-12-18 | 0770941 | q4-hw-fpga05 | 0.05 | 17.74, 17.79, 17.61 | 56.36 | 13.09-13.67 | 0.23-0.30 | `7f01275c3c17` |
| 2026-12-18 | 0770941 | q4-hw-fpga | 0.06 | 17.88, 17.77, 17.90 | 55.92 | 13.00-13.14 | 0.19-0.25 | `7f01275c3c17` |
| 2026-12-18 | 0770941 | q4-hw-fpga08 | 0.08 | 17.86, 17.86, 17.69 | 55.99 | 13.03-13.53 | 0.32-0.56 | `7f01275c3c17` |
| 2026-12-18 | 0770941 | q4-hw-fpga10 | 0.10 | 17.75, 17.84, 17.91 | 56.06 | 12.99-13.19 | 0.43-0.59 | `7f01275c3c17` |
| 2026-12-18 | 0770941 | q4-hw-fpga15 | 0.15 | 17.58, 17.52, 17.40 | 57.07 | 14.30-14.71 | 2.51-2.64 | `7f01275c3c17` |
| 2026-12-18 | 0770941 | q4-hw-fpga20 | 0.20 | 17.13, 17.15, 17.26 | 58.30 | 15.39-15.56 | 4.28-4.43 | `7f01275c3c17` |

Notes:
- Ids are identical at every share.
- Shares 0.05 to 0.10 are indistinguishable from FPGA off: every FPGA rep falls inside or
  next to the off range (17.78-17.96). The 0.4% seen in the five-rep run does not repeat.
- From 0.15 up the FPGA is a loss: the calling thread waits 2.5 to 4.4 ms/step for it.
- Conclusion: on this card the routed-expert split does not speed up Qwen4 decode. The CPU
  kernels read expert weights several times faster than the card streams them, and each
  batch has a fixed cost of about 120 µs at K=2. Serving stays GPU-only for Qwen4.

## 2026-12-18 Qwen4 FMA scalar loops and Engram prefetch, main against PR 1 (engines 2b80681, ec0c307)

Same machine and pinning, GPU config, no FPGA. `2b80681` is main; `ec0c307` is the
`perf/qwen4-quick-wins` head rebased onto it. Five interleaved chat rounds (main, head,
main, head, ...), then one `long` rep each because the chat gain cleared 3%. Serving was
stopped for the whole pass.

| date | engine | model | config | workload | prompt tok | prefill tok/s | decode tok/s | ms/step | MTP | n-gram | peak RSS GiB | peak GPU MiB | ids sha256 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | 2b80681 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 31.15 ±0.9% | 17.84 ±0.4% | 56.0 | 73/88 | 44/50 | 17.03 | 3512 | `7f01275c3c17` | n=5, main |
| 2026-12-18 | ec0c307 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 37.86 ±1.0% | 19.93 ±0.2% | 50.2 | 73/88 | 44/50 | 17.02 | 3512 | `7f01275c3c17` | n=5, PR 1 |
| 2026-12-18 | 2b80681 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 16.82 | 11.08 | 90.3 | 51/66 | 4/5 | 17.22 | 3512 | `f27c6c7e02f2` | n=1, main |
| 2026-12-18 | ec0c307 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 18.34 | 11.87 | 84.2 | 51/66 | 4/5 | 17.22 | 3512 | `f27c6c7e02f2` | n=1, PR 1 |

Per-rep chat ms/step: main 56.05, 56.04, 56.25, 55.85, 55.73; head 50.21, 50.02, 50.18,
50.19, 50.04. Every head rep is faster than every main rep.

Decode profile, ms/step (chat, median of 5; long, the single rep):

| stage | chat main | chat head | long main | long head |
|---|---|---|---|---|
| qsa | 11.61 | 9.02 | 41.62 | 39.13 |
| ple | 1.39 | 0.64 | 1.45 | 0.58 |
| hc | 6.43 | 6.33 | 6.71 | 6.67 |
| mtp | 2.82 | 2.56 | 5.10 | 4.86 |
| other | 3.29 | 0.94 | 3.51 | 1.09 |
| moe_routed, gdn, lm_head | unchanged | unchanged | unchanged | unchanged |

Notes:
- Ids are identical between main and head on both workloads (`7f01275c3c17` chat,
  `f27c6c7e02f2` long, the same hashes as the 2026-12-17 baseline).
- Chat decode: 56.0 to 50.2 ms/step, 17.84 to 19.93 tok/s (+11.7%). Prefill 31.2 to
  37.9 tok/s (+21.5%). qsa gives 2.6 ms (Indexer FMA), `other` 2.35 ms
  (`hc_combine_in_place` ran outside the stage timers), ple 0.75 ms (the read-ahead
  hint), mtp 0.26 ms.
- Long decode: 90.3 to 84.2 ms/step, 11.08 to 11.87 tok/s (+7.1%). Prefill 16.82 to 18.34
  tok/s (+9.0%): 1813 s to 1663 s over the 30,497-token prompt. qsa at long context is
  dominated by the sparse attention itself, so the Indexer FMA is a smaller share there
  (2.5 of 41.6 ms).

## 2026-12-19 Qwen4 parallel QSA decode attention kernels, main against PR 2 (engines dbb8dee, 998ea5b)

Same machine and pinning, GPU config, no FPGA. `dbb8dee` is main (includes PR 1);
`998ea5b` is the `perf/qwen4-qsa-kernel-s2` head (parallel `fwe_qsa_score` /
`fwe_qsa_prep` / `fwe_qsa_recur` kernels and K-column QSA batching). Five interleaved
`chat` rounds, three interleaved `medium` (3,424-token) rounds, then one `long`
(30,497-token) rep each. Serving was stopped for the whole pass.

| date | engine | model | config | workload | prompt tok | prefill tok/s | decode tok/s | ms/step | MTP | n-gram | peak RSS GiB | peak GPU MiB | ids sha256 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-19 | dbb8dee | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 37.66 ±0.7% | 19.87 ±0.8% | 50.3 | 73/88 | 44/50 | 17.02 | 3512 | `7f01275c3c17` | n=5, main |
| 2026-12-19 | 998ea5b | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 39.29 ±1.0% | 22.13 ±0.5% | 45.2 | 73/88 | 44/50 | 17.02 | 3522 | `7f01275c3c17` | n=5, PR 2 |
| 2026-12-19 | dbb8dee | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | medium | 3424 | 22.47 ±0.2% | 12.54 ±0.2% | 79.7 | 56/63 | 2/5 | 17.04 | 3512 | `dc6ad1279896` | n=3, main |
| 2026-12-19 | 998ea5b | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | medium | 3424 | 35.35 ±0.5% | 19.29 ±0.5% | 51.8 | 56/63 | 2/5 | 17.04 | 3522 | `dc6ad1279896` | n=3, PR 2 |
| 2026-12-19 | dbb8dee | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 18.31 | 11.83 | 84.5 | 51/66 | 4/5 | 17.22 | 3512 | `f27c6c7e02f2` | n=1, main |
| 2026-12-19 | 998ea5b | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 33.14 | 18.32 | 54.6 | 51/66 | 4/5 | 17.22 | 3522 | `f27c6c7e02f2` | n=1, PR 2 |

Per-rep decode ms/step:
- `chat`: main 50.32, 50.41, 50.86, 50.11, 50.26; head 45.18, 45.30, 45.02, 45.49, 45.06.
- `medium`: main 80.00, 79.70, 79.74; head 52.11, 51.83, 51.57.

Decode and prefill QSA profile (chat, median of 5; medium, median of 3; long, single rep):

| metric | chat main | chat head | medium main | medium head | long main | long head |
|---|---|---|---|---|---|---|
| decode `qsa` (ms/step) | 9.06 | 4.69 | 36.70 | 9.45 | 39.02 | 10.56 |
| decode `mtp` (ms/step) | 2.58 | 2.38 | 4.64 | 3.41 | 4.89 | 3.58 |
| prefill `qsa` (ms/token) | 2.99 | 1.89 | 21.02 | 4.80 | 31.05 | 6.43 |
| moe_routed, gdn, hc, ple, lm_head | unchanged | unchanged | unchanged | unchanged | unchanged | unchanged |

Notes:
- Ids are identical between main and head on every run of every workload (`7f01275c3c17`
  chat, `dc6ad1279896` medium, `f27c6c7e02f2` long).
- `chat` decode: 50.3 to 45.2 ms/step, 19.87 to 22.13 tok/s (+11.4%); prefill 37.66 to
  39.29 tok/s (+4.3%).
- `medium` (3,424 tokens) decode: 79.7 to 51.8 ms/step, 12.54 to 19.29 tok/s (+53.8%);
  prefill 22.47 to 35.35 tok/s (+57.3%, 152.4 s to 96.9 s).
- `long` (30,497 tokens) decode: 84.5 to 54.6 ms/step, 11.83 to 18.32 tok/s (+54.9%);
  prefill 18.31 to 33.14 tok/s (+81.0%, 1665.6 s to 920.2 s).
- Peak GPU memory rises by 10 MiB (3512 to 3522 MiB) for the shared `dev_attn` score,
  `alpha` and `p` scratch buffer (`16 * 32768 * 3 * 4` bytes = 6 MiB, plus alignment).

## 2026-12-19 Qwen4 worker-pool prewake and K=2 verify lm_head, main against PR 3 (engines 15c475c, 59d0ccd; post-rebase c8c4432, 11d74f0)

Same machine and pinning, GPU config, no FPGA. `15c475c` is main (includes PR 1 and PR 2);
`59d0ccd` is the `perf/qwen4-pool-prewake` head (bounded CPU worker-pool prewake overlapped
with CUDA FFN `hc_ffn` and router launches, active-only worker wake/join, and a single K=2
`output_hc_*` + `lm_head` launch per speculative verify batch) measured across `chat`,
`medium`, and `long`, followed by five interleaved post-rebase `chat` reps comparing main
`c8c4432` (includes #53 `ed641a7` and #54) against rebased head `11d74f0`. Serving was
stopped for each pass.

| date | engine | model | config | workload | prompt tok | prefill tok/s | decode tok/s | ms/step | MTP | n-gram | peak RSS GiB | peak GPU MiB | ids sha256 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-19 | 15c475c | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 39.19 ±1.0% | 21.95 ±0.9% | 45.6 | 73/88 | 44/50 | 16.97 | 3522 | `7f01275c3c17` | n=5, main |
| 2026-12-19 | 59d0ccd | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 39.89 ±0.7% | 24.09 ±0.9% | 41.5 | 73/88 | 44/50 | 16.97 | 3522 | `7f01275c3c17` | n=5, PR 3 |
| 2026-12-19 | 15c475c | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | medium | 3424 | 35.19 ±0.1% | 19.38 ±0.7% | 51.6 | 56/63 | 2/5 | 16.99 | 3522 | `dc6ad1279896` | n=3, main |
| 2026-12-19 | 59d0ccd | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | medium | 3424 | 35.53 ±0.5% | 20.93 ±0.3% | 47.8 | 56/63 | 2/5 | 16.99 | 3522 | `dc6ad1279896` | n=3, PR 3 |
| 2026-12-19 | 15c475c | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 33.24 | 18.12 | 55.2 | 51/66 | 4/5 | 17.16 | 3522 | `f27c6c7e02f2` | n=1, main |
| 2026-12-19 | 59d0ccd | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 33.52 | 19.52 | 51.2 | 51/66 | 4/5 | 17.17 | 3522 | `f27c6c7e02f2` | n=1, PR 3 |
| 2026-12-19 | c8c4432 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 39.51 ±0.5% | 22.15 ±0.2% | 45.1 | 73/88 | 44/50 | 16.97 | 3522 | `7f01275c3c17` | n=5, main post-#53/#54 |
| 2026-12-19 | 11d74f0 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 39.98 ±0.3% | 24.14 ±1.1% | 41.4 | 73/88 | 44/50 | 16.97 | 3522 | `7f01275c3c17` | n=5, PR 3 rebased |

Per-rep decode ms/step:
- `chat` (`15c475c` vs `59d0ccd`): main 45.92, 45.48, 46.21, 45.56, 45.39; head 41.42, 41.52, 41.59, 41.30, 42.07.
- `chat` post-rebase (`c8c4432` vs `11d74f0`): main 45.19, 45.14, 45.14, 45.00, 45.08; head 41.42, 41.41, 42.35, 41.39, 41.51 (`moe_routed` 12.49 -> 10.22, `lm_head` 3.79 -> 2.78).
- `medium`: main 52.29, 51.61, 51.60; head 48.00, 47.69, 47.78.

Every head rep is faster than every main rep.

Decode profile (chat, median of 5; medium, median of 3; long, single rep):

| metric | chat main | chat head | medium main | medium head | long main | long head |
|---|---|---|---|---|---|---|
| decode `moe_routed` (ms/step) | 12.72 | 10.12 | 12.89 | 10.22 | 13.58 | 11.05 |
| decode `lm_head` (ms/step) | 3.82 | 2.80 | 3.86 | 2.85 | 3.87 | 2.97 |
| decode `ple` (ms/step) | 0.71 | 0.41 | 0.56 | 0.41 | 0.80 | 0.47 |
| prefill `moe_routed` (ms/token) | 10.33 | 10.03 | 10.37 | 10.26 | 10.32 | 10.22 |
| gdn, qsa, hc, mtp, moe_shared, moe_router | unchanged | unchanged | unchanged | unchanged | unchanged | unchanged |

Notes:
- Ids are identical between main and head on every run of every workload (`7f01275c3c17`
  chat, `dc6ad1279896` medium, `f27c6c7e02f2` long).
- `fwe bench-cuda 200` on the Qwen4 `Q6_K` `lm_head` (`248320x2048`, 417.2 MB) measured
  K=1 at 4.19 ms (99.6 GB/s) and K=2 at 5.61 ms (74.3 GB/s), a 1.34x K=2/K=1 ratio,
  matching the 1.0 ms/step `lm_head` reduction across speculative verify steps.
- `chat` decode: 45.6 to 41.5 ms/step (-4.1 ms/step), 21.95 to 24.09 tok/s (+9.7%).
- `medium` (3,424 tokens) decode: 51.6 to 47.8 ms/step (-3.8 ms/step), 19.38 to 20.93
  tok/s (+8.0%).
- `long` (30,497 tokens) decode: 55.2 to 51.2 ms/step (-4.0 ms/step), 18.12 to 19.52
  tok/s (+7.7%).
- Idle CPU check (`fwe serve` after a 24-token completion and a 2 s settle, sampled over
  5.0 s via `/proc/<pid>/stat` and `/proc/<pid>/task/*/stat`): main 0.20% process CPU (1
  tick), head 0.00% process CPU (0 ticks), with all 20 threads parked in sleep state `S`
  at both endpoints.

## 2026-12-19 Qwen3.8 FPGA tiled prefill and share sweep (engines 6b2c0f9, e85cf28)

Same machine and pinning (16-thread desktop with RTX 3050 6 GB and Kintex XCKU5P FPGA,
descriptor-queue bitstream with `K_MAX = 4`, FPGA worker on CPU 16, XDMA polling on CPUs
17-19, 64 KiB-aligned model bundle). `6b2c0f9` is `main`; `e85cf28` is PR #46
(`feat/fpga-prefill-tiles`), which splits prefill chunks (`k > --fpga-max-k`) into `K_MAX`
column tiles submitted as one descriptor batch per matrix. Serving was stopped for every
section under the box lock.

### Decode and prefill share sweep (`chat`, five interleaved rounds, engine e85cf28)

| date | engine | model | config | workload | prompt tok | prefill tok/s | decode tok/s | ms/step | MTP | n-gram | peak RSS GiB | peak GPU MiB | ids sha256 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu | chat | 293 | 10.87 ±8.6% | 5.92 ±3.8% | 168.9 | 107/132 | 8/8 | 9.77 | 5578 | `b5d380bbe7e9` | n=5; prefill cpu_iq4xs 44.02 ms/tok (36.29-44.52); decode cpu_iq4xs 82.20 ms/step |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga08 | chat | 293 | 11.64 ±2.5% | 6.09 ±0.7% | 164.3 | 107/132 | 8/8 | 9.51 | 5578 | `b5d380bbe7e9` | n=5; FPGA 7.74 GB/s; prefill fpga_split 40.58 ms/tok (wait 0.12); decode wait 0.91 ms/step |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga10 | chat | 293 | 11.78 ±1.2% | 6.06 ±1.2% | 165.1 | 107/132 | 8/8 | 9.51 | 5578 | `b5d380bbe7e9` | n=5; FPGA 7.75 GB/s; prefill fpga_split 39.78 ms/tok (wait 0.20); decode wait 2.38 ms/step |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga12 | chat | 293 | 11.77 ±0.1% | 5.78 ±1.6% | 173.2 | 107/132 | 8/8 | 9.51 | 5578 | `b5d380bbe7e9` | n=5; FPGA 7.76 GB/s; prefill fpga_split 39.92 ms/tok (wait 1.13); decode wait 15.05 ms/step |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga14 | chat | 293 | 11.44 ±0.9% | 5.43 ±0.6% | 184.0 | 107/132 | 8/8 | 9.51 | 5578 | `b5d380bbe7e9` | n=5; FPGA 7.77 GB/s; prefill fpga_split 42.95 ms/tok (wait 5.41); decode wait 28.55 ms/step |

Min-max ranges over the five rounds (`chat`, 37,664 FPGA jobs and 1,760 tiled prefill calls
per FPGA run, 0 faults):
- `q38-gpu`: prefill 10.83-12.69 tok/s, decode 5.90-6.35 tok/s (157.4-169.4 ms/step).
- `q38-gpu-fpga08`: prefill 11.62-12.20 tok/s (wait 0.11-0.13 ms/tok), decode 6.04-6.13 tok/s (163.1-165.4 ms/step, wait 0.74-1.13).
- `q38-gpu-fpga10`: prefill 11.67-11.95 tok/s (wait 0.18-0.23 ms/tok), decode 5.98-6.13 tok/s (163.3-167.1 ms/step, wait 2.16-2.68).
- `q38-gpu-fpga12`: prefill 11.76-11.79 tok/s (wait 1.07-1.15 ms/tok), decode 5.64-5.82 tok/s (171.9-177.4 ms/step, wait 14.13-15.60).
- `q38-gpu-fpga14`: prefill 11.26-11.46 tok/s (wait 5.33-5.58 ms/tok), decode 5.38-5.44 tok/s (183.7-185.8 ms/step, wait 27.79-29.06).

### Prefill A/B at share 0.12 (`chat` and `prefill`, three interleaved rounds)

`prefill` (`bench/prompts/prefill.txt`) is 1,768 prompt tokens (`--max-tokens 1`, 55 chunks
of 32 plus 1 chunk of 8 = 9,856 tiled FPGA calls and 77,792 FPGA jobs per run, 0 faults).
`q38-gpu-fpga12-noprefill` passes `--no-fpga-prefill` so the card holds its 12% weight
slice in DDR4 but stays idle during prefill.

| date | engine | model | config | workload | prompt tok | prefill tok/s | decode tok/s | ms/step | MTP | n-gram | peak RSS GiB | peak GPU MiB | ids sha256 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-19 | 6b2c0f9 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu | chat | 293 | 10.94 ±1.1% | 5.93 ±0.8% | 168.5 | 107/132 | 8/8 | 9.78 | 5578 | `b5d380bbe7e9` | n=3, main (10.87-11.12 prefill, 5.85-5.95 decode) |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu | chat | 293 | 10.87 ±7.0% | 5.92 ±0.3% | 168.8 | 107/132 | 8/8 | 9.69 | 5578 | `b5d380bbe7e9` | n=3; prefill cpu_iq4xs 44.35 ms/tok (37.94-44.60) |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga12-noprefill | chat | 293 | 11.30 ±0.6% | 5.80 ±0.0% | 172.4 | 107/132 | 8/8 | 9.50 | 5578 | `b5d380bbe7e9` | n=3; prefill cpu_iq4xs 43.09 ms/tok (42.97-43.42), tiled=0 |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga12 | chat | 293 | 11.78 ±0.2% | 5.80 ±0.2% | 172.3 | 107/132 | 8/8 | 9.51 | 5578 | `b5d380bbe7e9` | n=3; FPGA 7.76 GB/s; prefill fpga_split 39.80 ms/tok (wait 1.15, 1.10-1.16), tiled=1760 |
| 2026-12-19 | 6b2c0f9 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu | prefill | 1768 | 10.83 ±1.4% | - | - | - | - | 9.78 | 5578 | `d7d7dbda84b6` | n=3, main (10.54-10.84 prefill) |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu | prefill | 1768 | 10.57 ±0.1% | - | - | - | - | 9.79 | 5578 | `d7d7dbda84b6` | n=3; prefill cpu_iq4xs 44.35 ms/tok (44.34-44.38, 10.57-10.60 tok/s) |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga12-noprefill | prefill | 1768 | 10.76 ±0.4% | - | - | - | - | 9.53 | 5578 | `d7d7dbda84b6` | n=3; prefill cpu_iq4xs 44.12 ms/tok (44.09-44.33, 10.75-10.83 tok/s), tiled=0 |
| 2026-12-19 | e85cf28 | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga12 | prefill | 1768 | 11.33 ±0.6% | - | - | - | - | 9.55 | 5578 | `d7d7dbda84b6` | n=3; FPGA 7.74 GB/s; prefill fpga_split 40.26 ms/tok (wait 0.38, 11.21-11.35 tok/s), tiled=9856 |

### Supporting probes: per-call overhead, CPU K plateau, and deep speculative draft

- **Per-call FPGA overhead (`fwe bench-fpga-calls --probe on`, 200 iters, shares 0.08-0.14):**
  calling-thread submit median is 1.5-5.6 µs (stage+copy 0.4-4.6 µs, ring push+unpark 0.9-1.1 µs).
  On the FPGA worker thread, non-engine cost is ~70-85 µs on uncached calls (`ffn_gate`/`ffn_down`:
  wake 5-12 µs, Q8_K pack+compare 2.5-18 µs, activation H2C 34-47 µs, BAR0 regs+START 0.7 µs,
  poll overshoot 2.5-2.8 µs, result C2H 15-24 µs) and ~30-38 µs on activation-cached `ffn_up`
  (H2C 0.1 µs, regs+START 0.2 µs).
- **CPU AVX2+FMA batched kernel plateau (`fwe bench-cpu`, `17408x5120` IQ4_XS, 16 threads):**
  `K=8`: 1.54 ms (0.193 ms/col, 1,158 GFLOP/s); `K=32`: 6.21 ms (0.194 ms/col, 1,148 GFLOP/s);
  `K=64`: 12.37 ms (0.193 ms/col, 1,153 GFLOP/s); `K=128`: 24.82 ms (0.194 ms/col, 1,149 GFLOP/s);
  all `out[0]=34521.6953`. The 8-column register micro-panel saturates AVX2+FMA by `K=8`, so
  raising prefill chunks past `K=32` yields no CPU FFN gain.
- **Deep speculative verify (`q38-gpu`, `chat`, n=2; `--spec-draft-max` caps at 7 because
  `MAX_DECODE_COLUMNS = 8` = 1 anchor + 7 drafts):**
  - `--spec-draft-max 4`: 4.33 ±1.4% decode tok/s (230.8 ms/step, `cpu_iq4xs` 109.0 ms/step),
    mean K/verify 3.48, accepted/pass 2.23, hist `[0:9 1:19 2:18 3:11 4:22]`, ids `b5d380bbe7e9`.
  - `--spec-draft-max 7`: 3.22 ±0.3% decode tok/s (310.2 ms/step, `cpu_iq4xs` 140.9 ms/step),
    mean K/verify 4.87, accepted/pass 2.59, hist `[0:8 1:18 2:16 3:8 4:10 5:2 6:3 7:6]`,
    ids `b5d380bbe7e9`.

Notes:
- **Bit-exactness:** every FPGA run (shares 0.08 to 0.14, tiled prefill on and off) produced
  identical greedy token ids to `q38-gpu` and `main` `6b2c0f9` (`b5d380bbe7e9` on `chat`,
  `d7d7dbda84b6` on `prefill`), with 0 FPGA faults.
- **Share 0.12 prefill wait vs prediction:** unlike the report's prediction that share 0.12
  finishes before the CPU during `K=32` prefill, on the 64 KiB-aligned bundle full-matrix CPU
  `cpu_iq4xs` runs at 44.0-44.35 ms/tok (faster than the 50.9 ms/tok baseline), so at share
  0.12 the calling thread waits **0.38 ms/tok on `prefill`** and **1.13-1.15 ms/tok on `chat`**
  (where the 5-token tail chunk submits 2 tiles for 5 tokens). Even with that wait, tiled
  prefill at 0.12 cuts prefill FFN time from 44.1-44.4 ms/tok to 39.8-40.3 ms/tok, beating
  `--no-fpga-prefill` by +4.2% on `chat` (11.78 vs 11.30 tok/s) and +5.3% on `prefill` (11.33
  vs 10.76 tok/s), and beating `q38-gpu` by +8.4% on `chat` and +7.2% on `prefill` (every
  `q38-gpu-fpga12` `prefill` rep at 11.21-11.35 tok/s beat every `q38-gpu`, `noprefill`, and
  `main` rep at 10.54-10.84 tok/s).
- **Default share stays 0.10 on the 7.75 GB/s bitstream:** at the 7.75 GB/s FPGA stream rate,
  share 0.10 finishes with negligible prefill wait (0.20 ms/tok, 11.78 tok/s, +8.4%) and wins
  decode (6.06 tok/s, +2.4%; share 0.08 reaches 6.09 tok/s, +2.9%), whereas share 0.12 crosses
  the `K=2` decode balance point (15.1 ms/step wait, 5.78-5.80 tok/s). Raising the MIG DDR4
  stream rate toward 9.6 GB/s moves the zero-wait balance point up to 0.12 (verified below on
  the 9.86 GB/s M4 bitstream).

### Post-review rerun on the 9.86 GB/s M4 bitstream (engine 1f8f4bf)

Same machine, pinning, and 64 KiB-aligned model bundle, after programming the **9.86 GB/s M4
bitstream** (333.25 MHz `axi_smc` switchboard, `MIG_STATUS = 0x0000a501`) and landing the
first-fault CPU bypass latch, load-time `queue_depth()` check, and `bench-fpga-calls` fault
check (`1f8f4bf`). Three interleaved `chat` rounds across `q38-gpu`, `q38-gpu-fpga10`, and
`q38-gpu-fpga12`, plus one `prefill` (1,768-token) A/B pass.

| date | engine | model | config | workload | prompt tok | prefill tok/s | decode tok/s | ms/step | MTP | n-gram | peak RSS GiB | peak GPU MiB | ids sha256 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-19 | 1f8f4bf | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu | chat | 293 | 11.14 ±8.2% | 5.90 ±3.0% | 169.5 | 107/132 | 8/8 | 9.72 | 5578 | `b5d380bbe7e9` | n=3 (9.86 GB/s M4 bitstream baseline, card off); prefill cpu_iq4xs 44.01 ms/tok (36.58-44.07); decode cpu_iq4xs 83.58 ms/step |
| 2026-12-19 | 1f8f4bf | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga10 | chat | 293 | 11.85 ±0.2% | 6.17 ±1.1% | 162.0 | 107/132 | 8/8 | 9.52 | 5578 | `b5d380bbe7e9` | n=3 (9.86 GB/s M4 bitstream); FPGA 9.73 GB/s; prefill fpga_split 39.74 ms/tok (wait 0.16, 0.15-0.16); decode wait 0.87 ms/step (0.76-1.24) |
| 2026-12-19 | 1f8f4bf | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga12 | chat | 293 | 11.93 ±0.3% | 6.23 ±0.2% | 160.6 | 107/132 | 8/8 | 9.52 | 5578 | `b5d380bbe7e9` | n=3 (9.86 GB/s M4 bitstream); FPGA 9.74 GB/s; prefill fpga_split 38.91 ms/tok (wait 0.22, 0.19-0.23); decode wait 1.62 ms/step (1.62-1.97) |
| 2026-12-19 | 1f8f4bf | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu | prefill | 1768 | 10.76 | - | - | - | - | 9.79 | 5578 | `d7d7dbda84b6` | n=1 (9.86 GB/s M4 bitstream baseline, card off); prefill cpu_iq4xs 44.51 ms/tok |
| 2026-12-19 | 1f8f4bf | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga12-noprefill | prefill | 1768 | 10.84 | - | - | - | - | 9.54 | 5578 | `d7d7dbda84b6` | n=1 (9.86 GB/s M4 bitstream); prefill cpu_iq4xs 44.29 ms/tok, tiled=0 |
| 2026-12-19 | 1f8f4bf | Qwen3.8-27B cpuffn-IQ4_XS | q38-gpu-fpga12 | prefill | 1768 | 11.44 | - | - | - | - | 9.56 | 5578 | `d7d7dbda84b6` | n=1 (9.86 GB/s M4 bitstream); FPGA 9.67 GB/s; prefill fpga_split 39.93 ms/tok (wait 0.19), tiled=9856 |

Notes (9.86 GB/s M4 bitstream):
- **Ids unchanged, zero faults:** every run matched `b5d380bbe7e9` (`chat`, 37,664 jobs, 1,760
  tiled calls) and `d7d7dbda84b6` (`prefill`, 77,792 jobs, 9,856 tiled calls) with 0 faults.
- **In-model DDR4 stream reaches 9.67-9.74 GB/s** (up from 7.74-7.77 GB/s on M3).
- **Share 0.12 crosses into a full prefill + decode win:** on `chat`, share 0.12 decode wait
  drops from **15.05 ms/step to 1.62 ms/step** (decode **5.78 -> 6.23 tok/s**, **+5.6%** over
  `q38-gpu` 5.90 tok/s; 160.6 vs 169.5 ms/step) and prefill wait drops from **1.13 to 0.22
  ms/tok** (**11.93 tok/s**, **+7.1%** over `q38-gpu` 11.14 tok/s). Share 0.10 reaches **11.85
  tok/s** prefill (+6.4%, wait 0.16 ms/tok) and **6.17 tok/s** decode (+4.6%, wait 0.87
  ms/step). On the 1,768-token `prefill` prompt, `q38-gpu-fpga12` reaches **11.44 tok/s**
  (`fpga_split` 39.93 ms/tok, wait 0.19 ms/tok), **+5.5%** over `--no-fpga-prefill` (10.84
  tok/s) and **+6.3%** over `q38-gpu` (10.76 tok/s).

## 2026-12-20 — Qwen4 grouped MoE prefill (decode-once expert rows)

Baseline `46ee053` and grouped `6442dc0`, same box, interleaved sessions, 3 reps each.
`moe_routed` (prefill profile, ms/token): 10.20 → 6.12 chat, 10.25 → 6.34 long, from
evaluating each expert's rows once per routed-token group (column-mapped K-column
kernels) instead of once per slot at K=1. Generated-token ids unchanged on both
workloads.

| date | engine | model | config | workload | prompt tok | prefill tok/s | decode tok/s | ms/step | MTP | n-gram | peak RSS GiB | peak GPU MiB | ids sha256 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-20 | 46ee053 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 40.09 ±0.5% | 24.65 ±0.9% | 40.6 | 73/88 | 44/50 | 16.97 | 3522 | `950ac1a4eea5` | n=3 |
| 2026-12-20 | 46ee053 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 35.27 ±0.2% | 20.44 ±0.0% | 48.9 | 51/66 | 4/5 | 17.17 | 3522 | `c79570c55077` | n=3 |
| 2026-12-20 | 6442dc0 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 47.30 ±0.5% | 25.32 ±0.3% | 39.5 | 73/88 | 44/50 | 16.97 | 3522 | `950ac1a4eea5` | n=3, grouped MoE |
| 2026-12-20 | 6442dc0 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 40.92 ±0.0% | 21.30 ±0.5% | 47.0 | 51/66 | 4/5 | 17.17 | 3522 | `c79570c55077` | n=3, grouped MoE |
| 2026-12-21 | 17a6c5b | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 47.32 ±0.9% | 25.09 ±0.7% | 39.9 | 73/88 | 44/50 | 16.97 | 3522 | `950ac1a4eea5` | n=3, gdn-sync A/B side |
| 2026-12-21 | 17a6c5b | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 40.99 ±0.1% | 21.07 ±0.7% | 47.5 | 51/66 | 4/5 | 17.17 | 3522 | `c79570c55077` | n=3, gdn-sync A/B side |
| 2026-12-21 | 8157d40 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | chat | 293 | 47.76 ±0.5% | 25.32 ±0.9% | 39.5 | 73/88 | 44/50 | 16.99 | 3548 | `950ac1a4eea5` | n=3, one sync per GDN mixer call; prefill +0.9% = noise, gdn stage 6.70 -> 6.72 ms/tok unchanged — branch parked |
| 2026-12-21 | 8157d40 | Qwen4-35B-A3B FWE-IQ4XS-HW | q4-hw | long | 30497 | 40.98 ±0.1% | 21.24 ±1.2% | 47.1 | 51/66 | 4/5 | 17.19 | 3548 | `c79570c55077` | n=3, one sync per GDN mixer call; prefill 0.0%, ids identical |
