#!/usr/bin/env bash
# Builds the llama.cpp fork's CPU-only reference: no CUDA, no host-tuned code, one dot-product path.
#
# usage: tools/glm5-ref/build_fork.sh FORK_DIR
# The flags pin the CPU kernels the golds come from:
#   GGML_NATIVE=OFF       no -mcpu=native; the ISA is the one named below
#   GGML_CPU_ARM_ARCH     aarch64: dotprod and fp16, no i8mm (whose two-row dot changes sums)
#   GGML_AVX2 and friends x86_64: AVX2, FMA, F16C, no AVX-512
#   GGML_CPU_REPACK=OFF   no interleaved weight repacking (its kernels sum in another order)
#   GGML_LLAMAFILE=OFF    no tinyBLAS for batched matmuls, so a prompt row equals a decode row
set -euo pipefail
fork=$1
arch_flags=()
case "$(uname -m)" in
    aarch64) arch_flags=(-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16) ;;
    x86_64) arch_flags=(-DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON) ;;
esac
cmake -S "$fork" -B "$fork/build-cpu" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
    "${arch_flags[@]}" -DGGML_CPU_REPACK=OFF -DGGML_LLAMAFILE=OFF -DGGML_OPENMP=ON -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$fork/build-cpu" -j "${JOBS:-16}" --target llama llama-tokenize llama-gguf
