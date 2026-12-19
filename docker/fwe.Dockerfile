# fwe-engine runtime image: the `fwe` binary with the CUDA backend, for linux/amd64 and
# linux/arm64. Kernels are compiled at runtime by NVRTC, so the build stage needs no CUDA
# toolkit; the final stage is the CUDA runtime image, which ships libnvrtc and its builtins.
# The host's NVIDIA container runtime provides libcuda when a GPU is attached.
ARG CUDA_VERSION=13.0.1
ARG UBUNTU_VERSION=24.04

FROM docker.io/library/ubuntu:${UBUNTU_VERSION} AS build
ARG RUST_VERSION=stable
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates curl gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}"
ENV PATH=/root/.cargo/bin:$PATH
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p fwe-cli --features cuda \
    && install -D -m 0755 target/release/fwe /out/fwe

FROM docker.io/nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}
COPY --from=build /out/fwe /usr/local/bin/fwe
RUN useradd --system --create-home --home-dir /var/lib/fwe fwe
USER fwe
WORKDIR /var/lib/fwe
ENTRYPOINT ["/usr/local/bin/fwe"]
CMD ["--help"]
