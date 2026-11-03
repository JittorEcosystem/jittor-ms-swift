#!/usr/bin/env bash
#SBATCH --job-name=msw-c19-cache-export
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-19/logs/export-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-19/logs/export-%j.err

set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-19"
MODEL_DIR=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
INPUT_JSONL=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
PYTHON="$STATE/envs/oracle/bin/python"
RUN_DIR="$TASK/runs/cached-dataset-20261104-a"

mkdir -p "$TASK/logs" "$TASK/home" "$TASK/tmp"
export PATH="$(dirname "$PYTHON"):$PATH"
export HOME="$TASK/home"
export TMPDIR="$TASK/tmp/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false
export CUDA19_EXPECTED_SAMPLE_COUNT=4
export CUDA19_SOURCE_ROOT="$STATE/envs/oracle/lib/python3.11/site-packages"
export CUDA19_RUN_DIR="$RUN_DIR"
export CUDA19_CACHE_DIR="$RUN_DIR/cache"
export CUDA19_DECLARED_CORE_PIN=0a23c2410cf3571e15200466b4caf4019f90d8cf
export CUDA19_ACTUAL_CORE_COMMIT=oracle-real-torch-no-jittor
export CUDA19_MAX_STEPS=2
export MODEL_DIR INPUT_JSONL

test -d "$MODEL_DIR"
test "$(wc -l < "$INPUT_JSONL")" -eq 4
test ! -e "$CUDA19_CACHE_DIR/train"
sha256sum "$INPUT_JSONL"
"$PYTHON" -c 'import importlib.metadata as m; print("ms-swift", m.version("ms-swift")); print("torch", m.version("torch"))'
bash "$TASK/tools/task_cached_dataset/run_public_roundtrip.sh" export
