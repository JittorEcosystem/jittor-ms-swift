#!/usr/bin/env bash
#SBATCH --job-name=msw-c06-idfb
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/identity-fallback-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/identity-fallback-%j.err
set -euo pipefail

TASK_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06
BASE_PYTHON=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/python
REPO=/home/xinshen/projects/ms-swift-cuda/ms-swift
SITE="$TASK_ROOT/export-merge/attempt-157176/site"
CACHE="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89"
SEQ_RUN=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261011-qwen2-seqcls-ddp-convergence-training-v2/shim/checkpoint-8
SEQ_SAMPLE=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261008-qwen2-seqcls-l2-grad3-v1/train.jsonl
EMBED_RUN=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261008-qwen2-embedding-sft-cli-361bf-r2/shim-output/checkpoint-3
EMBED_SAMPLE=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261008-qwen2-embedding-sft-cli-361bf-r2/train.jsonl
CASE_ROOT="$TASK_ROOT/runtime-identity-fallback/attempt-$SLURM_JOB_ID"

mkdir -p "$CASE_ROOT/tmp"
test -d "$SITE/torch" && test -s "$SEQ_RUN/model.safetensors" && test -s "$EMBED_RUN/model.safetensors"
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
export CUDA06_IDENTITY_REPO="$REPO" CUDA06_IDENTITY_SITE="$SITE"
export CUDA06_IDENTITY_SEQ_CHECKPOINT="$SEQ_RUN" CUDA06_IDENTITY_SEQ_SAMPLE="$SEQ_SAMPLE"
export CUDA06_IDENTITY_EMBED_CHECKPOINT="$EMBED_RUN" CUDA06_IDENTITY_EMBED_SAMPLE="$EMBED_SAMPLE"
export CUDA06_IDENTITY_RECEIPT="$CASE_ROOT/receipt.json"
export CUDA06_EXPECTED_SWIFT_CHECKOUT_COMMIT=88d727951203256baa564c643c651b6f8d90fd7e

cd "$REPO"
git rev-parse HEAD > "$CASE_ROOT/source-commit.txt"
sha256sum "$TASK_ROOT/source/test_identity_fallback.py" "$SEQ_RUN/model.safetensors" "$SEQ_RUN/config.json" "$SEQ_RUN/tokenizer.json" "$SEQ_RUN/args.json" "$SEQ_SAMPLE" "$EMBED_RUN/model.safetensors" "$EMBED_RUN/config.json" "$EMBED_RUN/tokenizer.json" "$EMBED_RUN/args.json" "$EMBED_SAMPLE" "$SITE/jittor-2.0.2.dist-info/direct_url.json" "$SITE/jittor_compat-2.0.2.dist-info/direct_url.json" "$SITE/jittor_ms_swift-2.0.0.dev1.dist-info/direct_url.json" > "$CASE_ROOT/input-sha256.txt"
"$BASE_PYTHON" -m pytest -q -s -p no:cacheprovider "$TASK_ROOT/source/test_identity_fallback.py" --junitxml="$CASE_ROOT/junit.xml"
