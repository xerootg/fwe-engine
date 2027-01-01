# Architecture

`fwe-engine` is a modular, Rust-first inference engine designed around **per-hardware native weight formats** and **heterogeneous execution** for Qwen3.8-27B across host CPU, discrete GPU, and FPGA accelerators.

## Crate Dependency Graph

```text
                ┌───────────────┐
                │   fwe-core    │  Pure domain types, topology, exact math, backend traits
                │ (zero deps)   │  Zero serde, zero I/O, zero unsafe
                └───────┬───────┘
         ┌──────────────┼──────────────┬───────────────────────────┬────────────────┐
         ▼              ▼              ▼                           ▼                ▼
  ┌─────────────┐ ┌───────────┐ ┌─────────────┐           ┌────────────────┐ ┌──────────────┐
  │ fwe-formats │ │fwe-runtime│ │ backend-cpu │           │backend-gpu-    │ │ backend-fpga │
  │ serde + I/O │ │  planner  │ │ SIMD tiled  │           │kernels (.cu +  │ │ XDMA + rings │
  │   packer    │ │  arenas   │ │  K-column   │           │vendor preludes)│ │ KU5P -> U200 │
  └──────┬──────┘ └─────┬─────┘ └──────┬──────┘           └────┬───────┬───┘ └──────┬───────┘
         │              │              │                       ▼       ▼            │
         │              │              │            ┌──────────────┐ ┌─────────────┐│
         │              │              │            │ backend-cuda │ │ backend-hip ││
         │              │              │            │ libcuda RAII │ │ amdhip RAII ││
         │              │              │            └──────┬───────┘ └──────┬──────┘│
         └──────────────┴──────────────┴───────────────────┴────────────────┴───────┘
                                       ▼
                                ┌─────────────┐
                                │   fwe-cli   │  Binary `fwe`: CLI, pack, bench, HTTP
                                └─────────────┘
```

The expert store sits beside that graph:

```text
   fwe-core ────────┐          the bank's decisions (`ExpertBank`)
                    ▼
   fwe-formats ─▶ fwe-expert-store ─▶ fwe-cli
   the store's      bank region (mmap, mlock), O_DIRECT
   format, plain    record reads, read workers
   reader, writer
```

`fwe-glm5-fixture` sits outside this graph: a test-asset crate (depends on `fwe-core` and
`fwe-formats` only) that generates the tiny GLM-5.3-Flash GGUF and the matching tiny `glm5v`
`mmproj` GGUF, and carries the llama.cpp fork's golds for the former. Engine crates use it only
as a dev-dependency.

`fwe-expert-store` sits between `fwe-core`, `fwe-formats` and the operating system: the expert
store's one place for `unsafe` code and raw system calls (the page size, page-aligned and locked
bank regions, `O_DIRECT` record reads, read workers). It decides nothing about which slot holds
which record, or whether that record landed: that stays in `fwe_core::expert_bank`, and the
store file's layout, its plain reader and its writer stay in `fwe_formats::expert_store`.

`fwe generate <gguf> --expert-store <store.k3xs>` serves GLM-5.3-Flash's routed experts from the
store through a bank. `fwe-cli` wires it (`glm5_expert_store`): the loader binds a MoE layer's
router and shared expert and no expert tensor, and the layer's experts are a
`fwe_core::glm5_ffn::RoutedExpertSource`. The runner applies a pass's MoE columns in one call
and sees no store: the source makes a run of columns resident, then hands each expert out as a
`SwiGlu` over its slot. The CLI is the one place that knows what a record holds for the model.
Before any loader runs, the registry proves the store against the GGUF (its layout is the
GGUF's plan, and one record of every MoE layer is the GGUF's bytes) and releases the pages that
proof read. The bank uses the fork's decaying LFU. The source applies its plan before it plans
again and selects with `RoutingKind::Applied`: it protects nothing, and no plan of its own is
refused once it fits the group's slots, where the recorded decode kinds can be refused under LFU
(`NoEvictableSlot`). `--expert-bank-lru` asks for LRU.

### Enforced Firewalls

1. **`fwe-core` has zero external dependencies.** Every domain invariant (`ModelConfig`, `LayerIndex`, `ColumnBatch`, `RowRange`, `TensorShape`, `WeightFormat`) is enforced at construction time ("parse, don't validate").
2. **`fwe-formats` owns all `serde` DTOs and bounded file I/O.** On-disk manifests are parsed through `read_bounded` and immediately converted into validated `fwe-core` types. Neither `fwe-core`, `fwe-runtime`, nor any backend depends on `serde`. `fwe-formats` also keeps GGUF shard registration next to the mapped memory it validates (the registration helper drives only the `fwe-core` `DeviceAllocator` trait and never names a backend crate) and isolates the disk prompt-cache OS primitives (`disk_cache_os`: advisory `flock`, `statvfs` free-space queries, and `posix_fadvise` page-cache release) and the shutdown-signal and listener-polling OS primitives (`signal_os`: two-phase async-signal-safe `SIGINT`/`SIGTERM` handlers installed via `sigaction`, per-watch trigger checks, checked `kill`, and bounded `poll`) so `fwe-cli`'s serving layer stays in safe Rust.
3. **`fwe-runtime` never depends on concrete hardware drivers.** It plans placement against `DeviceCapabilities`, allocates heap-boxed `DecodeArena` buffers once at startup, and dispatches work purely through `MatMulBackend` traits with zero allocations, locks, or panics on the hot loop.
4. **Each backend owns its native weight layout and hardware boundary:**
   - `fwe-backend-cpu`: cache-line-aligned SIMD-tiled 4-bit layouts and pinned thread-pool K-column execution.
   - `fwe-backend-gpu-kernels`: `#![forbid(unsafe_code)]` crate (depending only on `fwe-core`) embedding the shared `extern "C" __global__` device `.cu` units, entry-point table, and per-vendor CUDA/HIP preludes with zero host C++ or external headers.
   - `fwe-backend-cuda`: safe Rust RAII wrappers over the CUDA driver API (`libcuda`) and `libnvrtc` compiling the shared GPU kernel bundle with the CUDA prelude for warp-striped 4-bit matmuls, GQA attention, KV cache, GDN recurrence, and `lm_head`.
   - `fwe-backend-hip`: zero-link-time-dependency `dlopen` facade and RAII wrappers over `libamdhip64.so.7` and `libhiprtc.so.7`, compiling the shared GPU kernel bundle with the HIP prelude and `-ffp-contract=off` / IEEE denormals for wave32 RDNA targets (`gfx1151`). Two HIP-only device units live beside the shared bundle: the arena streaming-read kernel (read-only ABI verification plus the coarse-grained weight-arena bandwidth bench) and the device contract probe compiled from `fwe-backend-gpu-kernels`' shared probe unit at backend initialization; neither has a CUDA consumer yet.
   - `fwe-backend-fpga`: pure Rust XDMA/BAR control, lock-free host-RAM descriptor/completion rings, and board-agnostic DDR4 memory management supporting burst-aligned IQ4_XS and dense CPTC trellis formats, using on-chip UltraRAM (URAM) for multi-column activation tiles and accumulators.
5. **`fwe-expert-store` owns the expert store's system boundary and the elastic KV virtual-memory allocator:** every `unsafe` block and raw system call for the expert store (anonymous memory, `mlock`, `O_DIRECT`) lives there and nowhere else, and so do the elastic KV OS primitives (`elastic_vm`: page-aligned `PROT_NONE` virtual reservations committed to physical pages on demand and released with `MADV_DONTNEED` + `PROT_NONE` on shrink, plus the `/proc/meminfo` availability and `/proc/self/statm` resident-set probes). The store file's plain reader and writer are edge persistence and stay in `fwe-formats`; the portable elastic element-slice types and allocators every cache composes are pure safe Rust in `fwe-core` (`elastic`). It makes no decision of its own and keeps no state of its own: every plan is `ExpertBank::select`, a record is resident only once the store landed it (`ExpertBank::land`), and a read that failed voids its assignment (`ExpertBank::void`). A model's routed experts are served from the bank by the CLI, the one place that knows what a record holds for the model; the store crate knows records and slots.

## Execution Model (Role-Split Default)

On a workstation combining a DDR5 host CPU, a VRAM-constrained discrete GPU, and an FPGA card:

1. **GPU** holds full attention layers, KV cache, linear-attention (GDN) recurrent state, and the output projection (`lm_head`), keeping bandwidth-sensitive KV reads on GDDR6. Batched prefill above the offload threshold streams weights over pinned double-buffered PCIe staging rings.
2. **CPU + FPGA** split every resident feed-forward (FFN) weight matrix by output row ranges proportional to measured sustained memory bandwidth.
3. **Async overlap:** For each split FFN matmul (carrying `K` columns natively under MTP / n-gram speculative decoding), the runtime submits the FPGA slice first, executes the CPU slice immediately across pinned P-cores, and joins the FPGA completion flag as CPU threads finish.

## Exactness Contract

- **One declared [`ReferenceOrder`](crates/core/src/reference_order.rs) per backend binary:** Every backend crate declares a single compile-time `ReferenceOrder` constant (never a runtime switch or mode flag), and `fwe-core` owns the pure-Rust reference arithmetic for each named order:
  - **`GgmlCpuNeon`** (`ggml-cpu-neon@028082ef8`, `fwe-backend-cpu`): ggml's `aarch64` NEON `vec_dot` association and `-std=gnu11` contraction order reproduced in `ggml_dot`, `ggml_ops`, `glm5`, `glm5_ffn`, `glm5_mla`, `glm5_indexer`, and `kda`, checked bit-for-bit against the pinned llama.cpp fork CPU build.
  - **`CudaMmvq`** (`cuda-mmvq-{fourwarp,onewarpmoe,mmq}-fastmath@028082ef8`, `fwe-backend-cuda`): the pinned fork's production CUDA fast-math order (`-use_fast_math`, FTZ subnormal flushing, hardware `MUFU` special-function tables, four warps per dense row, one warp per routed MoE token-expert pair, and `mmq` prefill tiles).
  - **`IeeeLane32`** (`ieee-lane32@v1`, `fwe-backend-hip` and future Level Zero backends): IEEE-754 binary32 round-to-nearest-even on every `f32` operation, subnormals preserved, implicit contraction disabled (`-ffp-contract=off`) with every fused site written explicitly as `fma`, source-defined `exp` polynomial and division-free Newton reciprocal sequence (no division, square root, or vendor hardware special functions in device kernels), integer `dp4a` byte-product sums, and an explicit 32-lane xor butterfly tree (`ieee_lane32`).
- **Batch and slot invariance within an order:** Output bits for a token never depend on batch composition, slot position, expert bank size, or which device of the same `ReferenceOrder` computed a row.
- **Cross-order refusal:** Canonical order identifiers appear in `/props`, digest lines, regression gold headers, canary tables, and checkpoints. Gold sets are keyed by `(model sha256, order id)`; comparing digests or restoring checkpoints across two distinct order identifiers is refused (`ReferenceOrder::require_same_order`), never reported as a numeric bit drift.
- **Hardware-native packed weight formats (Qwen3.8 `.fwe` bundles / CPTC trellis):** CPU, CUDA, and FPGA `.fwe` bundle backends reproduce `fwe_core::quant::vec_dot_iq4_xs_q8_k` bit-for-bit; experimental compressed weight formats (such as CPTC trellis) are gated by KL divergence against high-precision reference logits and tool-call JSON validity.
