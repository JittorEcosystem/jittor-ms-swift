#!/usr/bin/env bash
#SBATCH --job-name=msw-c06-seqcls
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/seqcls-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06/output/seqcls-%j.err
set -euo pipefail

TASK_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-06
SOURCE_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-06/export-merge/repository
BASE_PYTHON=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/python
REPO=/home/xinshen/projects/ms-swift-cuda/ms-swift
CHECKPOINT=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261011-qwen2-seqcls-ddp-convergence-training-v2/shim/checkpoint-8
SAMPLE=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261008-qwen2-seqcls-l2-grad3-v1/train.jsonl
CASE_ROOT="$TASK_ROOT/seq_cls/attempt-$SLURM_JOB_ID"
SITE="$TASK_ROOT/export-merge/attempt-157176/site"
CACHE="$TASK_ROOT/cache/cuda06-core507-cp311-cuda122-sm89"
OFFICIAL="$SOURCE_ROOT/upstream/snapshot/tests/test_align/test_cls.py"

mkdir -p "$CASE_ROOT/tmp"
test -d "$SITE/torch" && test -s "$CHECKPOINT/model.safetensors" && test -s "$SAMPLE" && test -s "$OFFICIAL"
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
export CUDA06_SEQCLS_CHECKPOINT="$CHECKPOINT" CUDA06_SEQCLS_SAMPLE="$SAMPLE"
export CUDA06_SEQCLS_RECEIPT="$CASE_ROOT/receipt.json"
export CUDA06_SEQCLS_MODEL_SHA256=a8f49579b29a30d2d4440f07aee285cc072e41def3d6d34cd527177ef69f8040
export CUDA06_SEQCLS_CONFIG_SHA256=cb2a68533176bc3376815a3ede24b9edaf2c127f2242779c744870665dc6212f
export CUDA06_SEQCLS_TOKENIZER_SHA256=bcfe42da0a4497e8b2b172c1f9f4ec423a46dc12907f4349c55025f670422ba9
export CUDA06_SEQCLS_ARGS_SHA256=af6b58bf1445b319494d293ba3cabd50830f7ec14ccdcfebb44a69d62fcef509
export CUDA06_SEQCLS_SAMPLE_SHA256=6b4c59a4db1d485ed940882326a83d31c26273c9e193a1e81d35dda6d5bd945c
export CUDA06_SEQCLS_OFFICIAL_SHA256=d22f650f93251e3a2b05c7361f0b4a174c794967ac11600720e1345a40ca788a
export CUDA06_SEQCLS_OFFICIAL_REFERENCE="$OFFICIAL"

cd "$REPO"
git rev-parse HEAD > "$CASE_ROOT/source-commit.txt"
sha256sum "$TASK_ROOT/source/test_seq_cls_checkpoint.py" "$OFFICIAL" "$SAMPLE" "$CHECKPOINT/model.safetensors" "$CHECKPOINT/config.json" "$CHECKPOINT/tokenizer.json" > "$CASE_ROOT/input-sha256.txt"
"$BASE_PYTHON" -m pytest -q -s -p no:cacheprovider "$TASK_ROOT/source/test_seq_cls_checkpoint.py" --junitxml="$CASE_ROOT/junit.xml"
