#!/bin/bash
# Inspect saved CUDA-23 adapter state on a Slurm compute node without retraining.
#SBATCH --job-name=msw-c23-tokens-diag
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1

set -euo pipefail
: "${SLURM_JOB_ID:?Must run inside a Slurm allocation}"
: "${SLURMD_NODENAME:?Must run on a Slurm compute node}"

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-23"
source="$base/source-audit/CUDA-23/downstream"
diagnostic_python="$base/envs/formal-candidate/bin/python"
formal_site="$base/envs/formal-candidate/lib/python3.11/site-packages"
inputs="$state/inputs"
scripts="$source/tools/training"
train_run="$state/output/152522/train/v0-20261104-000900"
checkpoint1="$train_run/checkpoint-1"
checkpoint2="$train_run/checkpoint-2"

test -x "$diagnostic_python"
test -s "$checkpoint1/adapter_model.safetensors"
test -s "$checkpoint2/adapter_model.safetensors"

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HOME="$state/cache/home" TORCH_HOME="$state/cache/torch"
export JITTOR_HOME="$state/cache/jittor" XDG_CACHE_HOME="$state/cache/xdg"
export HF_HOME="$state/cache/hf" TMPDIR="$state/tmp/$SLURM_JOB_ID"
export JT_BUILD_CACHE_NAME=cuda-23-special-token-08f2f16
export PYTHONPATH="$scripts:$source/tools:$formal_site"

mkdir -p "$TMPDIR" "$state/output/152522"
cd "$TMPDIR"
echo "CUDA23_CHECKPOINT_DIAGNOSTIC job=$SLURM_JOB_ID source_job=152522 node=$SLURMD_NODENAME"
date -u
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
"$diagnostic_python" -S -u "$scripts/diagnose_cuda23_checkpoint_updates.py" \
  --model /home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B \
  --token-file "$inputs/tokens.txt" \
  --checkpoint1 "$checkpoint1" --checkpoint2 "$checkpoint2" \
  --output "$state/output/152522/checkpoint-update-diagnostic.json"

echo CUDA23_CHECKPOINT_DIAGNOSTIC_DONE
