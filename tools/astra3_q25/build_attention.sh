#!/usr/bin/env bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=''
FA=${FLASH_CSRC:?FlashAttention csrc directory}
obj=${FLASH_BF16_96_OBJECT:?Prebuilt SM89 noncausal BF16 head-96 object}
inc=${JITTOR_SHIM_INCLUDE:?Jittor shim cpp_extension include directory}
nv=${NVCC:?CUDA 12.2 nvcc path}
sha256sum -c - <<EOF
67e8f0f7d373b75cb79dcef3cd9172424bd2d50320b547212aa6abb22f410ea8  $obj
8aff12bf7cab089990eb4a0b87349df8445c04515b7e64a47a934e7478fb2130  $FA/flash_attn/src/flash.h
f6fe4f23f1a0cdc83b35f901c75a87c7ca753bd056ae108e94e1163a842feeff  $inc/ATen/cuda/CUDAGeneratorImpl.h
EOF
sha256sum "$obj" "$FA/flash_attn/src/flash.h" "$inc/ATen/cuda/CUDAGeneratorImpl.h" visual_attention.cu > build.sha
mkdir -p minimal/ATen/cuda
{ echo '#include <cstdint>'; echo 'namespace at {'; sed -n '/^struct PhiloxCudaState {/,/^};/p' "$inc/ATen/cuda/CUDAGeneratorImpl.h"; echo '}'; } >minimal/ATen/cuda/CUDAGeneratorImpl.h
"$nv" -Iminimal -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC -shared -I"$FA/cutlass/include" -I"$FA/flash_attn/src" -I"$inc" visual_attention.cu "$obj" -o visual_attention.so
ldd -r visual_attention.so
sha256sum visual_attention.so
