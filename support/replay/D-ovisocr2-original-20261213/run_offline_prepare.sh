#!/usr/bin/env bash
set -euo pipefail
BASE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
MIG=$BASE/server-codex/migration-20261108
TASK=$MIG/workers/support-unit-sol-d
META=$TASK/evidence/ovisocr2-extra-20261213/r1-reuse-got-r17
CORE=$TASK/runtime/got-meta-factories-38696f73-20261213-r17
ROOT=/tmp/support-unit-sol-d-got-bf16-r5-20261212
P=$BASE/tasks/ADAPTER-TUNER/env/bin/python
B=$MIG/workers/support-unit-sol-b
TF_SITE=$BASE/tasks/DEPLOY-LORA-OFFICIAL-20261125/vllm29-env/lib/python3.11/site-packages
SOURCE=/home/xinshen/projects/ms-swift-cuda/jittor-lab/worktrees/support-unit-sol-f-swift-ff512877-20261208
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export JITTOR_TORCH_SHIM=1 JITTOR_CUDA_WHEEL_DISABLE=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export JITTOR_SOURCE_ROOT="$CORE" JITTOR_HOME="$ROOT/jit"
export JITTOR_TORCH_CACHE_ROOT="$ROOT/torch" JITTOR_TORCH_RUNTIME_ROOT="$ROOT/runtime" JITTOR_TORCH_HOME="$ROOT/home"
export TMPDIR="$ROOT/tmp" CUDA_VISIBLE_DEVICES=-1 JT_USE_CUDA=0 JT_BACKEND=cpu JT_CUDA_KERNEL_MATH=strict JT_BUILD_CUDA_ARCHS=89
export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0 JT_USE_PARALLEL_OP_COMPILER=0
export CUDA_HOME="$BASE/tasks/T04-GSPO-OFFICIAL-7B-20261124/shared-cuda13-v1/toolkit/nvidia/cu13"
export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" LD_LIBRARY_PATH="$CUDA_HOME/lib" LIBRARY_PATH="$CUDA_HOME/lib"
export PYTHONPATH="$ROOT/shim:$CORE/python:$TF_SITE:$B/private-runtime/sentencepiece-0.1.99:$B/private-runtime/pytest-vllm29:$SOURCE"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export D_GOT_COLLECT_NODE="$META/test_vision_original.py::test_ovis_ocr2"
export D_GOT_CPU_RECEIPT="$META/offline-imports.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
F=$MIG/workers/support-unit-sol-f
export PYTHONPATH="$F/private-runtime/ovis-vision-deps-20261208:$PYTHONPATH"
export D_GOT_CANONICAL_RESIZE_WORKER="$META/canonical_resize_worker.py"
export D_GOT_CANONICAL_RESIZE_EVIDENCE="$META/canonical-CPU-resize-preflight"
"$P" "$META/prepare_offline.py" > "$META/offline-prepare.console.log" 2>&1
