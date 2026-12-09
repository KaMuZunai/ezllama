#!/usr/bin/env bash
# scripts/build_engine_linux.sh - build the Linux engine package (out/ezllama-engine-linux-x64.zip).
#
#   CUDA_HOME=/usr/local/cuda LLAMA_DIR=/path/to/llama.cpp scripts/build_engine_linux.sh [engine-v1]
#
# Needs: the CUDA toolkit (nvcc, 12.8 or newer for RTX 50), CMake, Ninja, and a C++ compiler nvcc accepts. A distro
# whose GCC is newer than that (CUDA 13.2 stops at GCC 15) can point CC / CXX at an older one, for example
# conda-forge's gxx_linux-64=14.  LLAMA_DIR is llama.cpp at the commit in engine/third_party/ggml/VERSION.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-engine-v1}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
ARCHS=${CUDA_ARCHS:-"86;89;120"}
BUILD=${BUILD_DIR:-build/linux}
: "${LLAMA_DIR:?set LLAMA_DIR to a llama.cpp checkout at the pinned commit}"
export PATH="$CUDA_HOME/bin:$PATH"
compilers=()
if [ -n "${CC:-}" ] && [ -n "${CXX:-}" ]; then
  compilers=(-DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX")
fi
# the C++ runtime is linked in, so the package does not depend on the build machine's libstdc++ (libgcc stays
# shared: NVIDIA's libraries need libgcc_s, which every Linux has)
static=(-DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++")

cmake -G Ninja -S engine -B "$BUILD/engine" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_PORTABLE=ON -DSTRATA_MODEL=qwen4-35b-a3b "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DSTRATA_GGML_DIR="$LLAMA_DIR" "${compilers[@]}" "${static[@]}"
cmake --build "$BUILD/engine" --target strata

cmake -G Ninja -S engine/tools/vision -B "$BUILD/vision" -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=ON \
  -DSTRATA_PORTABLE=ON "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DLLAMA_DIR="$LLAMA_DIR" "${compilers[@]}" "${static[@]}"
cmake --build "$BUILD/vision" --target strata-vision

# BUILD_ONLY=1: the caller packages (the CI job keeps the compiled programs between runs)
[ -n "${BUILD_ONLY:-}" ] && exit 0

python3 scripts/package_engine.py --strata "$BUILD/engine/strata" --vision "$BUILD/vision/bin/strata-vision" \
  --cuda-libs "$CUDA_HOME/lib64" --llama "$LLAMA_DIR" --tag "$TAG" --out out \
  --build-info "{\"cuda\": \"$("$CUDA_HOME/bin/nvcc" --version | grep -o 'release [0-9.]*' | cut -d' ' -f2)\", \"archs\": \"$ARCHS\"}"
