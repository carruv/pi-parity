#!/usr/bin/env bash
# Configures and builds everything (CMake): tools/build.sh [ARCH] [BUILD_DIR]
#   ARCH = GPU architecture for nvcc: sm_75 (T500, T4), sm_80 (A100), sm_86 / sm_89 (RTX 30 / 40), sm_90 (H100);
#          default: read from nvidia-smi, else sm_75. BUILD_DIR default: build.
# On Windows (Git Bash) it loads the WinLibs GCC first (tools/env.sh); nvcc runs inside the MSVC environment
# (tools/nvcc.cmd).
set -e
cd "$(dirname "$0")/.."
ARCH=${1:-}
BUILD=${2:-build}
if [ -z "$ARCH" ]; then
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' .\r')
  ARCH=${CC:+sm_$CC}
  ARCH=${ARCH:-sm_75}
fi
if [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* || -n "${WINDIR:-}" ]]; then
  . tools/env.sh
  GENERATOR=(-G Ninja)
else
  GENERATOR=()
fi
cmake -S . -B "$BUILD" "${GENERATOR[@]}" -DPI_PARITY_CUDA_ARCH="$ARCH" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$BUILD" -j
echo "built: $BUILD/gpu/pi_parity (GPU architecture $ARCH), $BUILD/core_tests, $BUILD/reference"
