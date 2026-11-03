#!/usr/bin/env bash
#SBATCH --job-name=msw-c19-cache-sft
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-19/logs/slurm-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-19/logs/slurm-%j.err

set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-19"
MODEL_DIR=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
INPUT_JSONL=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
PYTHON="$STATE/envs/formal-candidate/bin/python"
OVERLAY_SITE="$TASK/envs/formal-candidate-0a23/lib/python3.11/site-packages"

mkdir -p "$TASK/logs" "$TASK/home" "$TASK/tmp" "$TASK/runs" "$TASK/cache/core-0a23/xdg"
export PATH="$(dirname "$PYTHON"):$PATH"
export PYTHONPATH="$OVERLAY_SITE:$STATE/envs/formal-candidate/lib/python3.11/site-packages"
export HOME="$TASK/home"
export TMPDIR="$TASK/tmp/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
export JITTOR_HOME="$TASK/cache/core-0a23/jittor"
export XDG_CACHE_HOME="$TASK/cache/core-0a23/xdg"
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JT_BUILD_CACHE_NAME=cuda19-cached-dataset-0a23
export JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1
export FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUDA19_EXPECTED_SAMPLE_COUNT=4
export CUDA19_DECLARED_CORE_PIN=0a23c2410cf3571e15200466b4caf4019f90d8cf
export CUDA19_ACTUAL_CORE_COMMIT=0a23c2410cf3571e15200466b4caf4019f90d8cf
export CUDA19_MAX_STEPS=2
export CUDA19_SOURCE_ROOT="$STATE/envs/formal-candidate/lib/python3.11/site-packages"
export CUDA19_RUN_DIR="$TASK/runs/cached-dataset-20261104-b"
export CUDA19_CACHE_DIR="$TASK/runs/cached-dataset-20261104-a/cache"
export MODEL_DIR INPUT_JSONL

test "$(wc -l < "$INPUT_JSONL")" -eq 4
test -f "$OVERLAY_SITE/jittor-2.0.2.dist-info/direct_url.json"
test -f "$OVERLAY_SITE/jittor_compat-2.0.2.dist-info/direct_url.json"
sha256sum "$INPUT_JSONL"
"$PYTHON" -c 'import importlib.metadata as m; print("ms-swift", m.version("ms-swift")); print("jittor", m.version("jittor")); print("jittor-compat", m.version("jittor-compat"))'
bash "$TASK/tools/task_cached_dataset/run_public_roundtrip.sh" sft
