#!/usr/bin/env bash
# Prepares a new Linux machine (Ubuntu 22.04 or 24.04, NVIDIA driver already installed) in one command:
#   bash tools/cloud_setup.sh [--bench] [--arch sm_XY] [--no-validate]
# 1) packages (build-essential, cmake, python3) and, if nvcc is missing, the CUDA Toolkit from the NVIDIA repository
#    (toolkit only: the driver is NOT touched; version: the highest 12.x supported by the driver, at most 12.8);
# 2) build (CMake; GPU architecture read from nvidia-smi);
# 3) quick validation: tools/validate.sh --quick;
# 4) with --bench: pi_parity bench (a few minutes) -> bench_<date>.json in the build folder.
# Works in WSL2 too (repository "wsl-ubuntu"). No keys, passwords or addresses are needed.
set -euo pipefail
cd "$(dirname "$0")/.."
BENCH=0; ARCH=""; VALIDATE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --bench) BENCH=1 ;;
    --arch) ARCH="$2"; shift ;;
    --no-validate) VALIDATE=0 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
  shift
done
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
log() { echo "[cloud_setup $(date +%H:%M:%S)] $*"; }

# ---- 0. checks
. /etc/os-release
case "$VERSION_ID" in 22.04|24.04) ;; *) log "WARNING: tested only on Ubuntu 22.04/24.04 (found $VERSION_ID)";; esac
command -v nvidia-smi >/dev/null || { log "nvidia-smi not found: a machine with the NVIDIA driver installed is needed"; exit 3; }
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader | sed 's/^/  GPU: /'
# CUDA version supported by the driver: "CUDA Version: 12.8" (older drivers) or "CUDA UMD Version: 13.0" (newer)
DRIVER_CUDA=$(nvidia-smi | sed -n -E 's/.*CUDA (UMD )?Version: *([0-9]+)\.([0-9]+).*/\2 \3/p' | head -1)
read -r CUDA_MAJOR CUDA_MINOR <<< "${DRIVER_CUDA:-0 0}"
[ "$CUDA_MAJOR" -ge 12 ] || { log "the driver supports CUDA $CUDA_MAJOR.$CUDA_MINOR: CUDA 12 or later is needed"; exit 3; }
WSL=0; grep -qi microsoft /proc/version && WSL=1

# ---- 1. packages
export DEBIAN_FRONTEND=noninteractive
log "system packages"
$SUDO apt-get update -q
$SUDO apt-get install -y -q build-essential cmake python3 wget ca-certificates procps
NVCC=$(command -v nvcc || ls -d /usr/local/cuda/bin/nvcc /usr/local/cuda-12*/bin/nvcc 2>/dev/null | sort -V | tail -1 || true)
if [ -z "$NVCC" ]; then
  TOOLKIT_MINOR=$(( CUDA_MAJOR > 12 ? 8 : (CUDA_MINOR > 8 ? 8 : CUDA_MINOR) ))
  if [ $WSL -eq 1 ]; then REPOSITORY=wsl-ubuntu; else REPOSITORY=ubuntu${VERSION_ID/./}; fi
  log "CUDA Toolkit 12.$TOOLKIT_MINOR from the NVIDIA repository ($REPOSITORY; toolkit only, no driver)"
  wget -q -O /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/$REPOSITORY/x86_64/cuda-keyring_1.1-1_all.deb"
  $SUDO dpkg -i /tmp/cuda-keyring.deb
  $SUDO apt-get update -q
  $SUDO apt-get install -y -q "cuda-toolkit-12-$TOOLKIT_MINOR"
  NVCC=/usr/local/cuda-12.$TOOLKIT_MINOR/bin/nvcc
fi
export PATH="$(dirname "$NVCC"):$PATH"
log "nvcc: $(nvcc --version | tail -1)"

# ---- 2. build
if [ -z "$ARCH" ]; then
  ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')"
fi
log "build (GPU architecture $ARCH, $(nproc) threads)"
cmake -S . -B build -DPI_PARITY_CUDA_ARCH="$ARCH" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build -j"$(nproc)" 2>&1 | grep -E "error|warning:" || true
[ -x build/gpu/pi_parity ] || { log "build failed"; exit 4; }

# ---- 3. quick validation
if [ $VALIDATE -eq 1 ]; then
  log "quick validation (tools/validate.sh --quick)"
  bash tools/validate.sh build --quick
fi

# ---- 4. benchmark
if [ $BENCH -eq 1 ]; then
  J="build/bench_$(date +%Y%m%d-%H%M).json"
  log "benchmark -> $J"
  build/gpu/pi_parity bench --json "$J" > /dev/null
fi
log "ready: build/gpu/pi_parity. A queue of long runs: tools/run_queue.sh start <queue file> --dir <persistent disk>"
