#!/bin/bash
set -euo pipefail
base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-01"
repo="$base/source-audit/CUDA-01/downstream"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JT_BUILD_CACHE_NAME=cuda-01-fixed-sft
export JITTOR_HOME="$state/output/protocol-150407.state/candidate/jittor"
export XDG_CACHE_HOME="$state/tmp/test-$SLURM_JOB_ID/xdg"
export TMPDIR="$state/tmp/test-$SLURM_JOB_ID"
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export JITTOR_ECOSYSTEM_TF32=0 JITTOR_ECOSYSTEM_CUDNN_BENCHMARK=0
mkdir -p "$TMPDIR" "$state/output"
cd "$repo"
echo "CUDA01_TEST_START job=$SLURM_JOB_ID node=$SLURMD_NODENAME repo=$repo commit=$(git rev-parse HEAD)"
date -u
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
CUDA01_REPO="$repo" CUDA01_STATE="$state" \
 "$state/envs/candidate/bin/python" -u "$base/source-audit/CUDA-01/run_adapted_snapshot_test.py"
echo CUDA01_ADAPTED_SNAPSHOT_TEST_PASSED
