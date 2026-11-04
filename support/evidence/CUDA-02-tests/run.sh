#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?}"
state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task=$state/tasks/CUDA-02
source=$state/source-audit/CUDA-02/checkout
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export TOKENIZERS_PARALLELISM=false HF_DEACTIVATE_ASYNC_LOAD=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JITTOR_ECOSYSTEM_TF32=0 OMP_NUM_THREADS=8
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export JITTOR_HOME=$task/cache/jittor JT_BUILD_CACHE_NAME=cuda-02-fp32
export XDG_CACHE_HOME=$task/cache/xdg-jittor HF_HOME=$task/cache/hf-jittor
export CUDA02_TEST_OUT=$task/output/$SLURM_JOB_ID/runtime-identity.json
mkdir -p "$task/output/$SLURM_JOB_ID" "$task/tmp/official-tests"
cd "$task/tmp/official-tests"
"$task/envs/jittor/bin/python" -u "$task/official-tests/run_official_pytest.py"
