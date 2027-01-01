# Agent & Engineering Guidelines

Read [`ARCHITECTURE.md`](ARCHITECTURE.md) and this file before designing, editing, or reviewing code in this repository.

## 1. Core Engineering Philosophy

- **Pre-release — zero legacy:** Never add backwards-compatibility shims, schema converters, transitional adapters, or dead-code fallbacks. When a model or interface is wrong, replace it cleanly and update all callers, tests, and examples together.
- **Git is for history — code describes the present:** Never write filenames, test names, fixtures, docstrings, comments, or strings narrating prior audits, waves, tracks, sprints, phases, milestones, `"smell"`/`"followup"`/`"regression"` grab-bags, historical workarounds, retired architectures, or `"fix for X"` lore. Code, tests, and comments must always describe the current domain and invariants directly.
- **Compile-time encapsulation, SPOT & DRY:** Follow the subsystem boundaries in [`ARCHITECTURE.md`](ARCHITECTURE.md). Enforce invariants through types, private fields, parse-don't-validate constructors, cohesive traits, exhaustive matches, and Cargo dependency boundaries.
- **Never use an ad hoc source scanner as a test or architectural guarantee:** Do not write, add, or retain a test, script, build step, or CI check that searches, tokenizes, or parses source code to police architecture, ownership, duplication, or code shape. Flag any such check as an engineering violation during review. Remove it, identify the invariant at stake, and enforce it at its owner. Test observable behavior through real interfaces.
- **Self-contained tests:** All unit and integration tests must build synthetic fixtures (for example via `tempfile::tempdir()`) or use committed test assets. Never depend on local model checkpoints or private paths in `cargo test`.
- **Public privacy discipline:** Never commit LAN/WAN IP addresses, private hostnames, credentials, network topologies, console paths, or machine config dumps. Refer to hardware generically by capability.
- **Pushing to `origin`:** Push only after clean, verified local commits. **Never rewrite remote history or force-push** (`--force`, `--force-with-lease`) without explicit owner discussion.

### Ownership and Transitions

- Before changing a subsystem, identify the owning type, the authoritative transition or calculation, and its invariants. Fix a missing boundary before extending behavior that relies on it.
- Moving fields into a public bag or splitting a long `impl` across files leaves responsibility unchanged. Put state transitions behind owner methods, keep fields private to the owning module, and exercise the public workflow.
- When several inputs promise the same action, find the owning operation before writing a new branch. Callers supply intent; the owner decides validity and effects. An overridable default trait method cannot guarantee a mandatory check.

## 2. Crate Boundaries & Hard Invariants

Target crate firewalls are defined in [`ARCHITECTURE.md`](ARCHITECTURE.md):

- **`crates/core` (`fwe-core`):** Pure Qwen3.8 and GLM-5.3-Flash domain models, topology types, tensor shapes, weight format specs, backend trait contracts, and pure deterministic reference math. **Zero `serde`, zero I/O, zero `unsafe`, zero external crate dependencies.**
- **`crates/formats` (`fwe-formats`):** Edge persistence, `serde` bundle manifests, bounded byte I/O (`read_bounded`), bounded image and data-URL decoding into validated RGB buffers, `mmproj` GGUF metadata and tensor-directory validation, and offline hardware-native weight packing/loading. Constructs strictly validated `fwe-core` domain values with zero runtime hooks into `runtime` or backends. Like `disk_cache_os`, the `signal_os` module keeps the OS boundary of graceful-shutdown signal handling and listener readiness polling (two-phase async-signal-safe `SIGINT`/`SIGTERM` handlers, per-watch triggers, checked `kill`, and bounded `poll`) out of `fwe-cli`'s serving layer.
- **`crates/runtime` (`fwe-runtime`):** Placement planner, pre-allocated typed arenas, immutable execution plan, native K-column (MTP / n-gram) scheduler, and lock-free async overlap orchestration.
  - **Hot-path safety:** Zero heap allocations, zero locks (`Mutex`/`RwLock`), zero unbounded channels (`mpsc::channel`), and zero `.unwrap()` / `.expect()` / `panic!` on decode/dispatch paths.
  - **Debug stack safety:** Heap-box large runtime structs and scratch arenas so `cargo test -p fwe-runtime --lib` never overflows debug stacks.
- **`crates/backend-cpu` (`fwe-backend-cpu`):** Pinned thread-pool orchestration and SIMD decode-once K-column kernels owning CPU-tiled weight layouts. Must match `fwe-core` reference reduction order bit-for-bit.
- **`crates/backend-gpu-kernels` (`fwe-backend-gpu-kernels`):** Shared `extern "C" __global__` device `.cu` units, entry-point table, and per-vendor CUDA/HIP preludes. `#![forbid(unsafe_code)]`, depends on `fwe-core` only, zero host C++ or external headers.
- **`crates/backend-cuda` (`fwe-backend-cuda`):** Safe Rust RAII CUDA driver lifecycle (`libcuda` contexts, device arenas, pinned staging rings, streams, events, NVRTC PTX compilation and module loading) over the shared GPU kernel bundle in `fwe-backend-gpu-kernels`. Zero C++ host orchestration.
- **`crates/backend-hip` (`fwe-backend-hip`):** Safe Rust RAII AMD HIP runtime lifecycle (`libamdhip64.so.7` contexts, arenas, explicit-coherence host buffers, registered read-only mappings, streams, `libhiprtc.so.7` wave32 ELF compilation, and zero-`unsafe` AMDHSA ELF metadata verification) over `fwe-backend-gpu-kernels` with zero link-time ROCm dependency.
- **`crates/backend-fpga` (`fwe-backend-fpga`):** Pure Rust userspace driver for XDMA/BAR control, lock-free host-RAM descriptor/completion rings, and board-agnostic DDR4 weight allocation (single-channel Kintex UltraScale+ through multi-channel Alveo U200 + QSFP28).
- **`crates/glm5-fixture` (`fwe-glm5-fixture`):** Test assets only: the deterministic tiny GLM-5.3-Flash GGUF and the fork's golds for it (`tools/glm5-ref` makes them). Depends on `fwe-core` and `fwe-formats` only; engine crates take it as a dev-dependency, never a normal one.
- **`crates/cli` (`fwe-cli`, binary `fwe`):** Owns CLI argument handling, offline packing commands, benchmark/exactness runners, HTTP serving, and the OS/network I/O of the commands themselves (an engine crate's own memory and file calls live in that crate). For GLM-5.3-Flash it also serves a layer's routed experts from the expert store's bank (`--expert-store`), checking the store against the GGUF, its layout and one record of every MoE layer, before any loader runs.
- **`crates/expert-store` (`fwe-expert-store`):** The expert store's operating-system side, and the one place its `unsafe` code and raw system calls live (the format's plain reader and writer stay in `fwe-formats`): the page size for the expert store and the CLI, page-aligned (optionally locked) bank regions, the K3XS store file read in whole records (page cache or `O_DIRECT`), the read-worker pool, the store bank whose lookup names the resident slots and the misses, and the elastic KV virtual-memory allocator (`elastic_vm`: page-aligned `PROT_NONE` reservations, on-demand page commit/release, and the `/proc/meminfo` + `/proc/self/statm` memory probes). It decides nothing and keeps no state of its own: which slot holds which record, and whether that record landed, is `fwe-core`'s (`ExpertBank::land`, `ExpertBank::void`). A model's routed experts are served from the bank by the CLI (`fwe generate --expert-store`), which is the one place that knows what a record holds for the model.

## 3. Code Smell Radar — Actively Hunt & Bubble Up

While reading or modifying code, actively hunt for structural smells — fix in-scope smells cleanly and report out-of-scope smells in a `### Smells / Follow-ups Spotted` section (with exact `file:line` references) in every completion report:

1. **God-structs & monolithic match ladders:** Accumulating unrelated state on one struct or repeating N-variant `match` ladders instead of composing a cohesive trait or metadata table.
2. **Snowflake paths & backdoor constructors:** Any command, test helper, or flag constructing or mutating an entity outside its canonical validated path.
3. **Duplicate logic, drifted SPOTs & magic literals:** Copy-pasted quant math, alignment constants, validation bounds, or reduction formulas duplicated across crates instead of composed from `fwe-core`.
4. **Leaky internal variants & scattered ban checks:** Exposing an internal-only enum variant publicly and rejecting it with scattered caller checks.
5. **Ad-hoc conversions & silent data/metadata drops:** Unchecked casts (`as u32`/`as usize` truncating sizes), NaN-unsafe clamps, or loaders silently dropping tensor metadata or alignment requirements.
6. **Encapsulation leaks:** Shadow fields duplicating authoritative state or bypassing owner transitions via `pub(crate)` fields.
7. **Asymmetric coverage across sibling variants:** Adding a format, placement mode, or op to one backend/planner branch while silently omitting peers.
8. **Unbounded I/O or missing error propagation:** Raw `std::fs::read` without byte caps on untrusted/manifest files, or swallowing backend/hardware errors.

## 4. Verification Gates (Before Completing Work)

Run all applicable gates after your final edit and report exact results:

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo clippy --no-default-features --all-targets -- -D warnings`
4. `cargo test -p fwe-runtime --lib` (debug stack safety)
5. `cargo test --workspace`
6. Include **`### Smells / Follow-ups Spotted`** (or explicitly state `None spotted`) in every completion report.
