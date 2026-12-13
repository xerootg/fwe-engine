# fwe-engine

A focused, Rust-first, modular inference engine for Qwen3.8-27B built around hardware-native weight formats and heterogeneous execution across host CPU, discrete GPU, and FPGA accelerators.

## Design Goals

- **Hardware-native weight formats:** Offline weight compilation produces aligned, mmap-ready per-device layouts (SIMD-tiled CPU weights, warp-striped GPU weights, burst-aligned FPGA weights, and dense FPGA trellis formats such as CPTC).
- **Role-split heterogeneous scheduling:** Attention, KV cache, linear-attention state, and vocabulary projection stay on high-bandwidth GPU memory while feed-forward matrices split asynchronously across CPU P-cores and FPGA DDR4 channels, with native multi-column (MTP / n-gram) batching.
- **Rust-first execution:** Placement planning, memory arenas, execution scheduling, CUDA driver lifecycle, and FPGA descriptor-ring control live in safe Rust; device kernels remain minimal and strictly bounded.
- **Bit-exactness & quality gates:** Every backend sharing a weight format matches the authoritative reduction order bit-for-bit; denser formats are gated by KL divergence and tool-call JSON validity.

## Workspace Layout

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for crate firewalls and invariants, and [`AGENTS.md`](AGENTS.md) for engineering guidelines and verification gates.

## Quick Verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --no-default-features --all-targets -- -D warnings
cargo test -p fwe-runtime --lib
cargo test --workspace
```

## License

GNU General Public License v3.0 ([`LICENSE`](LICENSE)). Upstream specification files in [`docs/spec/qwen3.8-27b/`](docs/spec/qwen3.8-27b/README.md) retain their upstream Apache-2.0 notices.
