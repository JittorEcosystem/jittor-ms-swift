#!/usr/bin/env bash
#SBATCH --job-name=msw-c06-rm
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/rm-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/rm-%j.err
set -euo pipefail

TASK_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06
SOURCE_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-06/export-merge
BASE_PYTHON=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/python
REPO="$SOURCE_ROOT/repository"
CASE_ROOT="$TASK_ROOT/rm/attempt-$SLURM_JOB_ID"
SITE="$TASK_ROOT/export-merge/attempt-157176/site"
CACHE="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89"
BASE_MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
DATA=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-11/fixed-preference.jsonl
OFFICIAL="$REPO/upstream/snapshot/tests/train/test_ppo.py"

mkdir -p "$CASE_ROOT/tmp"
test -d "$SITE/jittor" && test -d "$SITE/torch" && test -s "$DATA" && test -s "$OFFICIAL"
export PATH="$(dirname "$BASE_PYTHON"):/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin:$PATH"
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc JT_BUILD_NVCC_PATH=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export PYTHONPATH="$SITE:$REPO/tools" CUDA_VISIBLE_DEVICES=0
export HOME="$CASE_ROOT/home" TMPDIR="$CASE_ROOT/tmp" JITTOR_HOME="$CACHE/jittor"
export JITTOR_TORCH_CACHE_ROOT="$CACHE/torch-shim" XDG_CACHE_HOME="$CACHE/xdg" CUDA_CACHE_PATH="$CACHE/cuda"
export TORCH_HOME="$CACHE/torch" TORCH_EXTENSIONS_DIR="$CACHE/torch-extensions" JITTOR_TORCH_EXTENSIONS_DIR="$CACHE/jittor-torch-extensions"
export TRITON_HOME="$CACHE/triton" TRITON_CACHE_DIR="$CACHE/triton/cache" HF_HOME="$TASK_ROOT/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0
export JT_USE_CUDA=1 JT_BUILD_CUDA_ARCHS=89 JT_USE_PARALLEL_OP_COMPILER=0 JT_CUDA_KERNEL_MATH=strict
export JT_BUILD_CACHE_NAME=cuda06-dpo-public-step
export CUDA06_BASE_MODEL="$BASE_MODEL" CUDA06_DATASET="$DATA" CUDA06_RECEIPT="$CASE_ROOT/receipt.json" CUDA06_OFFICIAL_TEST="$OFFICIAL"
export CUDA06_EXPECTED_MODEL_SHA256=9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad
export CUDA06_EXPECTED_DATASET_SHA256=5fd06bff17bc409ce5d69325b68abcef5bdd4d9549ba317746c1d0be051808e4
export CUDA06_EXPECTED_OFFICIAL_SHA256=3000188bd99ee8d98b087ed5c61f9dad42c1028d9269ed288814400162007246
cd "$REPO"
sha256sum tools/task_cuda06_dpo/test_rm_local.py upstream/snapshot/tests/train/test_ppo.py
"$BASE_PYTHON" -m pytest -q -s -p no:cacheprovider tools/task_cuda06_dpo/test_rm_local.py --junitxml="$CASE_ROOT/junit.xml"
