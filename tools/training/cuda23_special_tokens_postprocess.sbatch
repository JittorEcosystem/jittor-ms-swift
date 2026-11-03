#!/bin/bash
# Reuse CUDA-23 checkpoints from the completed public Swift SFT run. This job
# performs the embedding audit and fresh-process CUDA adapter reload only.
#SBATCH --job-name=msw-c23-tokens-post
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1

set -euo pipefail
: "${SLURM_JOB_ID:?Must run inside a Slurm allocation}"
: "${SLURMD_NODENAME:?Must run on a Slurm compute node}"

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-23"
source="$base/source-audit/CUDA-23/downstream"
candidate_python="$state/venv/bin/python"
framework_site="$state/venv/lib/python3.11/site-packages"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
inputs="$state/inputs"
scripts="$source/tools/training"
run="$state/output/152671"
train_run="$run/train/v0-20261104-004738"
checkpoint1="$train_run/checkpoint-1"
checkpoint2="$train_run/checkpoint-2"

test -x "$candidate_python"
test "$(git -C "$source" rev-parse HEAD)" = 08f2f16bd9859d438d79567e0bf51ecc20c76251
test "$(git -C "$state/vcs/jittor-0a23" rev-parse HEAD)" = 0a23c2410cf3571e15200466b4caf4019f90d8cf
test -s "$run/runtime-sft.json"
test -s "$checkpoint1/adapter_model.safetensors"
test -s "$checkpoint2/adapter_model.safetensors"

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT
unset NPROC_PER_NODE NNODES NODE_RANK MASTER_ADDR MASTER_PORT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HOME="$state/cache/home" TORCH_HOME="$state/cache/torch"
export JITTOR_HOME="$state/cache/jittor" XDG_CACHE_HOME="$state/cache/xdg"
export HF_HOME="$state/cache/hf" TMPDIR="$state/tmp/$SLURM_JOB_ID"
export JT_BUILD_CACHE_NAME=cuda-23-special-token-08f2f16
export PYTHONPATH="$framework_site:$scripts:$source/tools"
export JITTOR_ECOSYSTEM_PACKAGE_SITE="$framework_site"

mkdir -p "$TMPDIR" "$run"
cd "$TMPDIR"
echo "CUDA23_POSTPROCESS_START job=$SLURM_JOB_ID source_job=152671 node=$SLURMD_NODENAME"
date -u
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
sha256sum "$scripts/audit_new_special_tokens.py" "$scripts/run_swift_cli_cuda.py"

"$candidate_python" -u "$scripts/audit_new_special_tokens.py" audit \
  --model "$model" --dataset "$inputs/train.jsonl" --token-file "$inputs/tokens.txt" \
  --checkpoint1 "$checkpoint1" --checkpoint2 "$checkpoint2" \
  --output "$run/embedding-audit.json"

# A fresh Python process must reload the saved adapter and exercise CUDA logits
# and a bounded generation containing the added token.
"$candidate_python" -u "$scripts/run_swift_cli_cuda.py" reload-forward \
  --runtime-report "$run/runtime-reload.json" \
  --model "$model" --adapter "$checkpoint2" --token-file "$inputs/tokens.txt" \
  --output "$run/reload-audit.json"

echo CUDA23_SPECIAL_TOKENS_POSTPROCESS_PASSED
