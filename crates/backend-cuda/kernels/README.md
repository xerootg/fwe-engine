# Minimal CUDA Device Kernels

Device-side `.cu` kernels live in this directory and obey one strict boundary:

- Only `extern "C" __global__` compute loops (grouped-query attention, GDN recurrence step,
  warp-striped 4-bit matmul, RMSNorm, SwiGLU) belong here.
- Zero C++ host orchestration, zero `cudaMalloc`/`cudaStreamCreate` wrappers, zero cuBLAS
  runtime state.
- `fwe-backend-cuda` compiles `.cu` files to PTX/cubin and manages contexts, RAII device
  arenas, pinned staging rings, streams, events, and kernel launches strictly in safe Rust
  via the CUDA driver API (`libcuda`).
