# Expert-bank reference rig

Checks fwe's expert bank (`fwe_core::expert_bank`) against the llama.cpp fork's own MoE cache
planner, `moe_cache_lru` in `src/llama-moe-cache.cpp` at the fork commit pinned in
`run_fork_bank.sh`. The struct is cut verbatim from the fork at build time, so the reference is the
fork's code, not a port of it.

| File | What it does |
|---|---|
| `bank_replay.cpp` | Replays a routing trace through `moe_cache_lru` with the fork's protection window and per-kind dispatch, and prints the same report and digest as `fwe bench-bank`. Usage in its header. |
| `run_fork_bank.sh FORK_DIR OUT ARGS...` | Cuts the struct out of the fork, builds `bank_replay` and runs it with `ARGS`. |
| `make_synthetic_trace.py OUT` | The deterministic synthetic trace the replay test uses (decode, columns, prompt batches, scans, torn records). |
| `make_golds.sh FORK_DIR` | Regenerates `crates/formats/tests/data/synthetic.trace` and `bank-replay.gold`. |

`fwe bench-bank` lands every planned fill in the bank before it reads the next record, as the
fork's cache reads it before it goes on; the fork's own cache needs no such step, so the
reference does not either. The digest folds what each plan decided, before anything is read.

A trace from a real server (`LLAMA_EXPERT_STORE_TRACE`) is compared the same way: run
`fwe bench-bank` and `run_fork_bank.sh` with the same groups and policy (the slot counts for the
script are the ones `fwe bench-bank` prints) and compare the digest lines. Real traces are
production data and never belong in this repository.
