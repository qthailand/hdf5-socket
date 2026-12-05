#!/usr/bin/env bash
# Start the GUI under NVIDIA Nsight Systems, ready for Diagnostics > Advanced Profiling > Start Capture.
#
#   tools/nsys_capture.sh [gui.py arguments ...]            # capture on demand (Start Capture button)
#   NSYS_MODE=whole NSYS_DURATION=60 tools/nsys_capture.sh  # capture the first 60 s after a delay
#
# Reports: $HSI_NSYS_DIR (default ./profiles)/hsi_<pid>[.N].nsys-rep ; open them in Nsight Systems
# or summarise with the Export Report button / `nsys stats`.
# NVTX ranges are switched on here (HSI_NVTX=1); the camera process inherits it.
set -euo pipefail
cd "$(dirname "$0")/.."

export HSI_NVTX=1
export HSI_NSYS_DIR="${HSI_NSYS_DIR:-$PWD/profiles}"
mkdir -p "$HSI_NSYS_DIR"
PYTHON="${PYTHON:-python3}"
MODE="${NSYS_MODE:-range}"

# cuda: kernels, memcpy, sync calls; nvtx: our ranges; osrt: blocking OS calls (GIL / semaphores / sockets)
COMMON=(--trace=cuda,nvtx,osrt --cuda-memory-usage=false --sample=none --cpuctxsw=process-tree
        --force-overwrite=true -o "$HSI_NSYS_DIR/hsi_%p")
# Python call stacks in the timeline (nsys 2023.3+): add  --python-sampling=true --python-sampling-frequency=1000

if [ "$MODE" = "whole" ]; then
  exec nsys profile "${COMMON[@]}" --delay="${NSYS_DELAY:-10}" --duration="${NSYS_DURATION:-30}" \
       "$PYTHON" gui.py "$@"
else
  # each Start Capture (cudaProfilerStart ... cudaProfilerStop) writes one report
  exec nsys profile "${COMMON[@]}" --capture-range=cudaProfilerApi --capture-range-end=repeat \
       "$PYTHON" gui.py "$@"
fi
