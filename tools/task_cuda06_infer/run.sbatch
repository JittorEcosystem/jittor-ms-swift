#!/usr/bin/env bash
#SBATCH --job-name=msw-c06-infer-stream
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/slurm-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/slurm-%j.err
set -euo pipefail

TASK_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06
SOURCE_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-06
BASE_PYTHON=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/python
CORE_SITE=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/tasks/CUDA-30/overlay/site
MODEL=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/models/qwen2.5-1.5b-instruct-3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34
REPO="$SOURCE_ROOT/repository"
SITE="$TASK_ROOT/overlay/site"
LOGDIR="$TASK_ROOT/output"

mkdir -p "$TASK_ROOT/cache" "$TASK_ROOT/tmp/$SLURM_JOB_ID" "$SITE" "$LOGDIR"
cp -a "$CORE_SITE/jittor" "$CORE_SITE/torch" \
  "$CORE_SITE/jittor-2.0.2.dist-info" "$CORE_SITE/jittor_compat-2.0.2.dist-info" "$SITE/"

export PATH="$(dirname "$BASE_PYTHON"):/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin:$PATH"
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export JT_BUILD_NVCC_PATH="$nvcc_path"
export PYTHONPATH="$SITE:$REPO/tools"
export CUDA_VISIBLE_DEVICES=0
export HOME="$TASK_ROOT/home" TMPDIR="$TASK_ROOT/tmp/$SLURM_JOB_ID"
export JITTOR_HOME="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89/jittor"
export JITTOR_TORCH_CACHE_ROOT="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89/torch-shim"
export XDG_CACHE_HOME="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89/xdg"
export CUDA_CACHE_PATH="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89/cuda"
export TORCH_HOME="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89/torch"
export TORCH_EXTENSIONS_DIR="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89/torch-extensions"
export JITTOR_TORCH_EXTENSIONS_DIR="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89/jittor-torch-extensions"
export TRITON_HOME="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89/triton"
export TRITON_CACHE_DIR="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89/triton/cache"
export HF_HOME="$TASK_ROOT/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0
export JT_USE_CUDA=1 JT_BUILD_CUDA_ARCHS=89 JT_USE_PARALLEL_OP_COMPILER=0 JT_CUDA_KERNEL_MATH=strict
export CUDA06_MODEL="$MODEL"
export CUDA06_RECEIPT="$TASK_ROOT/output/infer-stream-$SLURM_JOB_ID.json"
export CUDA06_SOURCE_HEAD="$(git -C "$REPO" rev-parse HEAD)"

"$BASE_PYTHON" -m pip install --no-deps --no-build-isolation --target "$SITE" \
  "git+file://$REPO@$CUDA06_SOURCE_HEAD"

cd "$REPO"
"$BASE_PYTHON" -m pytest -q -s tools/task_cuda06_infer/test_stream_local.py
