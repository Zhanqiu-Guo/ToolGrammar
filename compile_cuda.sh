#!/usr/bin/env bash
# Build the hw4 CUDA kernels used by minitorch.cuda_kernel_ops (run on a GPU node).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p minitorch/cuda_kernels
nvcc -o minitorch/cuda_kernels/combine.so --shared src/combine.cu -Xcompiler -fPIC
nvcc -o minitorch/cuda_kernels/softmax_kernel.so --shared src/softmax_kernel.cu -Xcompiler -fPIC
nvcc -o minitorch/cuda_kernels/layernorm_kernel.so --shared src/layernorm_kernel.cu -Xcompiler -fPIC
