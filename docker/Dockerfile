# TensorFold native (Zig) CUDA server for Amazon-FMR/Ergo-1.1T-EXL3 (mul1 default, opt-in mcg) on 4x NVIDIA DGX Spark (GB10, sm_121, aarch64).
#
# TP=4 across spark1..spark4 over ConnectX-7 (NCCL + optional RoCE), weights served from spark1 over NFS.
# Build context: recipe repository root (this file is docker/Dockerfile; patches/engine/ and patches/engine-mul1/ are COPYed).

ARG CUDA_VERSION=13.3.1
ARG UBUNTU=ubuntu24.04

# ---------------------------------------------------------------------------------------------------------------------
# Toolchain: CUDA devel (nvcc 13.3) + git/curl/cmake + Zig 0.17.0.
FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS toolchain
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256
ARG ZIG_ARCH=aarch64
ARG ZIG_URL=https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_ARCH}-linux-${ZIG_VERSION}.tar.xz
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils cmake libibverbs-dev \
 && rm -rf /var/lib/apt/lists/*
RUN test -n "${ZIG_SHA256}" || { echo "ZIG_SHA256 build arg is required" >&2; exit 1; } \
 && curl -fsSL --retry 3 -o /tmp/zig.tar.xz "${ZIG_URL}" \
 && echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && ln -s /opt/zig/zig /usr/local/bin/zig \
 && test "$(zig version)" = "${ZIG_VERSION}"

# ---------------------------------------------------------------------------------------------------------------------
# Engine build: TensorFold at TF_REF, patches/engine/*.patch applied in filename order, kernels for SM only.
FROM toolchain AS build
ARG XGRAMMAR_REPO=https://github.com/mlc-ai/xgrammar.git
ARG XGRAMMAR_TAG=v0.2.8
ARG XGRAMMAR_COMMIT=97787376faee5ed8466cfad57c99855e4ce2f6aa
RUN git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules "${XGRAMMAR_REPO}" /src/xgrammar \
 && test "$(git -C /src/xgrammar rev-parse HEAD)" = "${XGRAMMAR_COMMIT}" \
 && test "$(git -C /src/xgrammar describe --tags --exact-match)" = "${XGRAMMAR_TAG}"

ARG TF_REPO=https://github.com/ashhart/TensorFold.git
ARG TF_REF
WORKDIR /src/tensorfold
RUN test -n "${TF_REF}" || { echo "TF_REF build arg is required" >&2; exit 1; } \
 && git init -q . \
 && git remote add origin "${TF_REPO}" \
 && git fetch -q --depth 1 origin "${TF_REF}" \
 && git checkout -q --detach FETCH_HEAD \
 && commit="$(git rev-parse HEAD)" \
 && if [[ "${TF_REF}" =~ ^[0-9a-f]{40}$ ]] && [[ "${commit}" != "${TF_REF}" ]]; then \
      echo "fetched ${commit}, expected ${TF_REF}" >&2; exit 1; fi \
 && echo "TensorFold ${TF_REPO} ${TF_REF} -> ${commit}"

ARG ERGO_MCG=0
COPY patches/engine/ /opt/tf-patches/engine/
COPY patches/engine-mul1/ /opt/tf-patches/engine-mul1/
RUN shopt -s nullglob \
 && patches=(/opt/tf-patches/engine/*.patch) \
 && if [[ "${ERGO_MCG}" != "1" ]]; then patches+=(/opt/tf-patches/engine-mul1/*.patch); fi \
 && for p in "${patches[@]}"; do \
      echo "apply ${p#/opt/tf-patches/}"; git apply --check "${p}" && git apply "${p}" || exit 1; \
    done \
 && echo "${#patches[@]} engine patch(es) applied (ERGO_MCG=${ERGO_MCG})" \
 && git status --short | sed -n '1,50p'

ARG ZIG_VERSION=0.17.0
ARG SM=121
ARG ZIG_CPU=native
ARG ZIG_JOBS=
ARG STRIP=false
ARG PREFIX=/opt/tensorfold
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    test "$(cat .zig-version)" = "${ZIG_VERSION}" \
      || { echo "TensorFold needs Zig $(cat .zig-version), ZIG_VERSION=${ZIG_VERSION}" >&2; exit 1; } \
 && start=${SECONDS} \
 && zig build native grammar --prefix "${PREFIX}" --summary failures \
      ${ZIG_JOBS:+-j${ZIG_JOBS}} -Doptimize=fast -Dcpu="${ZIG_CPU}" -Dstrip="${STRIP}" \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc -Dsm="${SM}" -Dxgrammar=/src/xgrammar \
 && echo "zig build native grammar: $((SECONDS - start)) s" \
 && "${PREFIX}/native/bin/tensorfold-native" --version

RUN shopt -s nullglob \
 && mkdir -p "${PREFIX}/LICENSES/tensorfold" \
 && cp -r LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES "${PREFIX}/LICENSES/tensorfold/" \
 && cp /src/xgrammar/LICENSE "${PREFIX}/LICENSES/xgrammar-Apache-2.0.txt" \
 && cp /src/xgrammar/NOTICE "${PREFIX}/LICENSES/xgrammar-NOTICE.txt" \
 && patches=(/opt/tf-patches/engine/*.patch) \
 && if [[ "${ERGO_MCG}" != "1" ]]; then patches+=(/opt/tf-patches/engine-mul1/*.patch); fi \
 && { echo "tf_repo=${TF_REPO}"; echo "tf_ref=${TF_REF}"; echo "tf_commit=$(git rev-parse HEAD)"; \
      echo "tf_version=$("${PREFIX}/native/bin/tensorfold-native" --version)"; \
      echo "ergo_codebook=$(if [[ "${ERGO_MCG}" == "1" ]]; then echo mcg; else echo mul1; fi)"; \
      echo "zig=${ZIG_VERSION} cpu=${ZIG_CPU} sm=${SM} optimize=fast strip=${STRIP}"; \
      echo "arch=$(uname -m)"; \
      echo "nvcc=$(nvcc --version | grep -o 'V[0-9][0-9.]*' | head -1)"; echo "xgrammar=${XGRAMMAR_TAG} ${XGRAMMAR_COMMIT}"; \
      echo "patches=${#patches[@]}"; for p in "${patches[@]}"; do sha256sum "${p}"; done; \
    } > "${PREFIX}/BUILD-INFO" \
 && cat "${PREFIX}/BUILD-INFO"

# ---------------------------------------------------------------------------------------------------------------------
# Runtime: CUDA runtime + rdma-core/ibverbs + TensorFold native binary.
FROM nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU} AS runtime
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
ARG PREFIX=/opt/tensorfold
ARG TF_REPO
ARG TF_REF
ARG SM=121
ARG ZIG_VERSION=0.17.0
ARG PATCHES_HASH=dev
ARG ERGO_MCG=0
ARG NCCL_MIN=2.30.0
RUN apt-get update \
 && apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers rdma-core \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build ${PREFIX}/ ${PREFIX}/
RUN shopt -s nullglob \
 && so=$(find /usr/lib /lib -name 'libnccl.so.2*' | head -1) \
 && test -n "${so}" || { echo "no libnccl.so.2 in runtime image" >&2; exit 1; } \
 && ver=$( { grep -aoE '[0-9]+\.[0-9]+\.[0-9]+' "${so}" || true; } | { grep -xE '2\.[0-9]+\.[0-9]+' || true; } \
           | sort -u -t. -k1,1n -k2,2n -k3,3n | tail -1 ) \
 && echo "libnccl: ${so} (${ver:-unknown}), minimum ${NCCL_MIN}" \
 && ln -s "${PREFIX}/native/bin/tensorfold-native" /usr/local/bin/tensorfold-native \
 && ln -s "${PREFIX}/native/bin/tensorfold-native" /usr/local/bin/tensorfold \
 && tensorfold-native --version

LABEL tf.patches="${PATCHES_HASH}" \
      tf.engine="zig" \
      tf.model="ergo" \
      tf.codebook="${ERGO_MCG}" \
      tf.ref="${TF_REF}" \
      tf.repo="${TF_REPO}" \
      tf.sm="${SM}" \
      tf.zig="${ZIG_VERSION}"
WORKDIR /workspace
CMD ["tensorfold-native", "--help"]
