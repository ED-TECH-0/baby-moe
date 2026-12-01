#!/usr/bin/env bash
# Source this before any cargo command so candle's CUDA kernels build for sm_120.
# A user-local CUDA 12.8 toolkit (no root) is expected at $HOME/.local/cuda-12.8.
set -a
CUDA_HOME="${CUDA_HOME:-$HOME/.local/cuda-12.8}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
export CUDA_HOME NVCC
export CUDA_COMPUTE_CAP=120
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
set +a
