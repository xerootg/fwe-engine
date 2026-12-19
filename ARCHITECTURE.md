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

`fwe-glm5-fixture` sits outside this graph: a test-asset crate (depends on `fwe-core` and
`fwe-formats` only) that generates the tiny GLM-5.3-Flash GGUF and carries the llama.cpp fork's
golds for it. Engine crates use it only as a dev-dependency.

### Enforced Firewalls

1. **`fwe-core` has zero external dependencies.** Every domain invariant (`ModelConfig`, `LayerIndex`, `ColumnBatch`, `RowRange`, `TensorShape`, `WeightFormat`) is enforced at construction time ("parse, don't validate").
2. **`fwe-formats` owns all `serde` DTOs and bounded file I/O.** On-disk manifests are parsed through `read_bounded` and immediately converted into validated `fwe-core` types. Neither `fwe-core`, `fwe-runtime`, nor any backend depends on `serde`.
3. **`fwe-runtime` never depends on concrete hardware drivers.** It plans placement against `DeviceCapabilities`, allocates heap-boxed `DecodeArena` buffers once at startup, and dispatches work purely through `MatMulBackend` traits with zero allocations, locks, or panics on the hot loop.
4. **Each backend owns its native weight layout and hardware boundary:**
   - `fwe-backend-cpu`: cache-line-aligned SIMD-tiled 4-bit layouts and pinned thread-pool K-column execution.
   - `fwe-backend-gpu-kernels`: `#![forbid(unsafe_code)]` crate (depending only on `fwe-core`) embedding the shared `extern "C" __global__` device `.cu` units, entry-point table, and per-vendor CUDA/HIP preludes with zero host C++ or external headers.
   - `fwe-backend-cuda`: safe Rust RAII wrappers over the CUDA driver API (`libcuda`) and `libnvrtc` compiling the shared GPU kernel bundle with the CUDA prelude for warp-striped 4-bit matmuls, GQA attention, KV cache, GDN recurrence, and `lm_head`.
   - `fwe-backend-hip`: zero-link-time-dependency `dlopen` facade and RAII wrappers over `libamdhip64.so.7` and `libhiprtc.so.7`, compiling the shared GPU kernel bundle with the HIP prelude and `-ffp-contract=off` / IEEE denormals for wave32 RDNA targets (`gfx1151`).
   - `fwe-backend-fpga`: pure Rust XDMA/BAR control, lock-free host-RAM descriptor/completion rings, and board-agnostic DDR4 memory management supporting burst-aligned IQ4_XS and dense CPTC trellis formats, using on-chip UltraRAM (URAM) for multi-column activation tiles and accumulators.

## Execution Model (Role-Split Default)

On a workstation combining a DDR5 host CPU, a VRAM-constrained discrete GPU, and an FPGA card:

1. **GPU** holds full attention layers, KV cache, linear-attention (GDN) recurrent state, and the output projection (`lm_head`), keeping bandwidth-sensitive KV reads on GDDR6. Batched prefill above the offload threshold streams weights over pinned double-buffered PCIe staging rings.
2. **CPU + FPGA** split every resident feed-forward (FFN) weight matrix by output row ranges proportional to measured sustained memory bandwidth.
3. **Async overlap:** For each split FFN matmul (carrying `K` columns natively under MTP / n-gram speculative decoding), the runtime submits the FPGA slice first, executes the CPU slice immediately across pinned P-cores, and joins the FPGA completion flag as CPU threads finish.

## Exactness Contract

- **Same weight format across backends:** Every backend implementing a given `WeightFormat` must reproduce `fwe-core`'s deterministic reduction order bit-for-bit.
- **Fork-parity models (GLM-5.3-Flash):** the reference is the llama.cpp fork's CPU build; `fwe-core`'s `ggml_dot` (ggml's aarch64 NEON dot order), `ggml_ops`, `glm5`, `kda` and `glm5_ffn` reproduce its rounding, and every backend's GLM path is checked against them.
- **New weight formats (e.g., CPTC trellis):** Gated by KL divergence against reference high-precision logits and tool-call JSON validity on code/edit workloads.
