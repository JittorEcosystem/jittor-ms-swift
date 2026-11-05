#!/usr/bin/env bash
#SBATCH --job-name=msw-c06-export-merge
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/export-merge-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/export-merge-%j.err
set -euo pipefail

TASK_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06
SOURCE_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-06/export-merge
BASE_PYTHON=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/python
CORE_SITE=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/tasks/CUDA-30/overlay/site
REPO="$SOURCE_ROOT/repository"
CASE_ROOT="$TASK_ROOT/export-merge/attempt-$SLURM_JOB_ID"
SITE="$CASE_ROOT/site"
BASE_MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
ADAPTER=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-16/output/152928/candidate/swift-output/v0-20261104-023732/checkpoint-3
SAMPLE="$SOURCE_ROOT/inputs/cuda16-qwen2-0.5b-first-row.jsonl"
MERGED="$CASE_ROOT/merged-model"
RESULT="$CASE_ROOT/infer-results.jsonl"
RECEIPT="$CASE_ROOT/receipt.json"
CACHE="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89"

mkdir -p "$CASE_ROOT/tmp" "$SITE"
cp -a "$CORE_SITE/jittor" "$CORE_SITE/torch" \
  "$CORE_SITE/jittor-2.0.2.dist-info" "$CORE_SITE/jittor_compat-2.0.2.dist-info" "$SITE/"

export PATH="$(dirname "$BASE_PYTHON"):/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin:$PATH"
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export JT_BUILD_NVCC_PATH="$nvcc_path"
export PYTHONPATH="$SITE:$REPO/tools"
export CUDA_VISIBLE_DEVICES=0
export HOME="$CASE_ROOT/home" TMPDIR="$CASE_ROOT/tmp"
export JITTOR_HOME="$CACHE/jittor"
export JITTOR_TORCH_CACHE_ROOT="$CACHE/torch-shim"
export XDG_CACHE_HOME="$CACHE/xdg"
export CUDA_CACHE_PATH="$CACHE/cuda"
export TORCH_HOME="$CACHE/torch"
export TORCH_EXTENSIONS_DIR="$CACHE/torch-extensions"
export JITTOR_TORCH_EXTENSIONS_DIR="$CACHE/jittor-torch-extensions"
export TRITON_HOME="$CACHE/triton" TRITON_CACHE_DIR="$CACHE/triton/cache"
export HF_HOME="$TASK_ROOT/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0
export JT_USE_CUDA=1 JT_BUILD_CUDA_ARCHS=89 JT_USE_PARALLEL_OP_COMPILER=0 JT_CUDA_KERNEL_MATH=strict
export CUDA06_BASE_MODEL="$BASE_MODEL" CUDA06_ADAPTER="$ADAPTER"
export CUDA06_SAMPLE_DATASET="$SAMPLE" CUDA06_MERGED_DIR="$MERGED"
export CUDA06_INFER_RESULT="$RESULT" CUDA06_RECEIPT="$RECEIPT"
export CUDA06_SOURCE_HEAD="$(git -C "$REPO" rev-parse HEAD)"

"$BASE_PYTHON" -m pip install --no-deps --no-build-isolation --target "$SITE" \
  "git+file://$REPO@$CUDA06_SOURCE_HEAD"
cd "$REPO"
for init_attempt in 1 2 3; do
  log="$CASE_ROOT/pytest-init-$init_attempt.log"
  set +e
  "$BASE_PYTHON" -m pytest -q -s tools/task_cuda06_export_merge/test_merge_export.py 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  set -e
  if grep -q 'jit_utils was rebuilt and cannot be reloaded in this process' "$log"; then
    echo "Jittor core initialized by rebuild on attempt $init_attempt; retrying in the same job/cache/site."
    continue
  fi
  exit "$rc"
done
echo 'Jittor init did not stabilize after three same-job attempts.' >&2
exit 1
