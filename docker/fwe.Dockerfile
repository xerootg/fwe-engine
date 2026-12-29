# fwe-engine runtime image: the `fwe` binary with the CUDA backend, for linux/amd64 and
# linux/arm64. Kernels are compiled at runtime by NVRTC, so the build stage needs no CUDA
# toolkit, and the final stage adds only NVRTC (with its builtins) to the CUDA base image.
# The host's NVIDIA container runtime provides libcuda when a GPU is attached.
ARG CUDA_VERSION=13.0.1
ARG CUDA_APT_VERSION=13-0
# The NVRTC package that ships with CUDA 13.0.1, pinned so the image does not drift to a later patch.
ARG NVRTC_VERSION=13.0.88-1
ARG UBUNTU_VERSION=24.04

FROM docker.io/library/ubuntu:${UBUNTU_VERSION} AS build
ARG RUST_VERSION=1.100.1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates curl gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}"
ENV PATH=/root/.cargo/bin:$PATH
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p fwe-cli --features cuda \
    && install -D -m 0755 target/release/fwe /out/fwe

FROM docker.io/nvidia/cuda:${CUDA_VERSION}-base-ubuntu${UBUNTU_VERSION}
ARG CUDA_APT_VERSION
ARG NVRTC_VERSION
LABEL org.opencontainers.image.source=https://github.com/xerootg/fwe-engine \
      org.opencontainers.image.licenses=GPL-3.0-only \
      org.opencontainers.image.description="fwe inference engine with the CUDA backend"
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates \
      "cuda-nvrtc-${CUDA_APT_VERSION}=${NVRTC_VERSION}" \
      python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/fwe /usr/local/bin/fwe
COPY --chmod=0755 tools/canary/canary-fwe.sh /usr/local/bin/canary-fwe.sh
COPY --chmod=0755 tools/canary/gate.py /usr/local/share/fwe-canary/gate.py
RUN ln -s /usr/local/share/fwe-canary/gate.py /usr/local/bin/fwe-canary-gate \
    && useradd --system --uid 10001 --create-home --home-dir /var/lib/fwe fwe
USER 10001
WORKDIR /var/lib/fwe
ENTRYPOINT ["/usr/local/bin/fwe"]
CMD ["--help"]
