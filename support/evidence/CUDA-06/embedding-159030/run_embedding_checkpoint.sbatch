#!/usr/bin/env bash
#SBATCH --job-name=msw-c06-embed
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/embed-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/embed-%j.err
set -euo pipefail

TASK_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06
SOURCE_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-06/export-merge/repository
BASE_PYTHON=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/python
REPO=/home/xinshen/projects/ms-swift-cuda/ms-swift
RUN=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261008-qwen2-embedding-sft-cli-361bf-r2
CHECKPOINT="$RUN/shim-output/checkpoint-3"
SAMPLE="$RUN/train.jsonl"
CASE_ROOT="$TASK_ROOT/embedding/attempt-$SLURM_JOB_ID"
SITE="$TASK_ROOT/export-merge/attempt-157176/site"
CACHE="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89"
OFFICIAL_TEST="$REPO/tests/train/test_embedding.py"
OFFICIAL_INFER="$REPO/examples/train/embedding/qwen3/infer.py"

mkdir -p "$CASE_ROOT/tmp"
test -d "$SITE/torch" && test -s "$CHECKPOINT/model.safetensors" && test -s "$SAMPLE" && test -s "$OFFICIAL_TEST" && test -s "$OFFICIAL_INFER"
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
export JT_BUILD_CACHE_NAME=cuda06-seqcls-checkpoint-reload
export CUDA06_EMBED_CHECKPOINT="$CHECKPOINT" CUDA06_EMBED_SAMPLE="$SAMPLE"
export CUDA06_EMBED_RECEIPT="$CASE_ROOT/receipt.json"
export CUDA06_EMBED_MODEL_SHA256=30f06b97ae7ff55cc4bcf54e5e96b209ef3e8b7a01b7c2162455fc059375f39c
export CUDA06_EMBED_CONFIG_SHA256=ec4375cbe65456f6ea3537993287376ca3169c856d0b5353fb3e8eb0be0ad307
export CUDA06_EMBED_TOKENIZER_SHA256=bcfe42da0a4497e8b2b172c1f9f4ec423a46dc12907f4349c55025f670422ba9
export CUDA06_EMBED_ARGS_SHA256=35981ddd08a11b71baa4e4382e058cafc81c69d4e92041784c95ec5cdaa39530
export CUDA06_EMBED_SAMPLE_SHA256=6b69fd53a87c54615855f0eef31179855c0ea7eb1a99e38b9213108d6cf39d92
export CUDA06_EMBED_OFFICIAL_TEST_SHA256=e55239be19717f3317349ed5552cda0c6b3af55636ddfcdcd9965d0c7df86d93
export CUDA06_EMBED_OFFICIAL_INFER_SHA256=2e0f140da80d39905f57113785addb8d415fe1a0f6c6d979955e15e1cff9705c
export CUDA06_EMBED_OFFICIAL_TEST="$OFFICIAL_TEST" CUDA06_EMBED_OFFICIAL_INFER_EXAMPLE="$OFFICIAL_INFER"

cd "$REPO"
git rev-parse HEAD > "$CASE_ROOT/source-commit.txt"
sha256sum "$TASK_ROOT/source/test_embedding_checkpoint.py" "$OFFICIAL_TEST" "$OFFICIAL_INFER" "$SAMPLE" "$CHECKPOINT/model.safetensors" "$CHECKPOINT/config.json" "$CHECKPOINT/tokenizer.json" "$CHECKPOINT/args.json" > "$CASE_ROOT/input-sha256.txt"
"$BASE_PYTHON" -m pytest -q -s -p no:cacheprovider "$TASK_ROOT/source/test_embedding_checkpoint.py" --junitxml="$CASE_ROOT/junit.xml"
