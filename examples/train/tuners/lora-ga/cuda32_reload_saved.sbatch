#!/usr/bin/env bash
#SBATCH --job-name=msw-c32-reload
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-32/logs/reload-%j.log
set -euo pipefail

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-32"
python="$state/env/bin/python"
swift=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/swift
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
dataset=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
: "${CUDA32_TRAIN_RUN:?set CUDA32_TRAIN_RUN to the successful training run directory}"
adapter="$CUDA32_TRAIN_RUN/model/checkpoint-3/converted/default"
run="$state/output/reload-$SLURM_JOB_ID"

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0
export JT_CUDA_KERNEL_MATH=strict JT_BUILD_CACHE_NAME=cuda32-loraga JITTOR_TORCH_SKIP_EXT_BUILD=1
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
source "$state/cache/build-env.sh"
export XDG_CACHE_HOME="$state/cache/xdg" HF_HOME="$state/cache/hf"
export TMPDIR="$state/tmp/reload-$SLURM_JOB_ID"
mkdir -p "$run" "$TMPDIR"
test -s "$adapter/adapter_config.json"
test -s "$adapter/adapter_model.safetensors"
cd "$TMPDIR"

sha256sum "$model/config.json" "$model/model.safetensors" "$dataset" \
  "$adapter/adapter_config.json" "$adapter/adapter_model.safetensors" \
  | tee "$run/assets.sha256"

# Load the saved public adapter in this fresh Slurm/Python process.
"$python" "$swift" infer \
  --model "$model" --model_type qwen2 --template qwen \
  --adapters "$adapter" --infer_backend transformers \
  --val_dataset "$dataset" --stream false --max_new_tokens 4 \
  --torch_dtype float32 --device_map cuda:0 \
  2>&1 | tee "$run/reload.log"

"$python" - "$run/result.json" "$CUDA32_TRAIN_RUN" "$adapter" "$SLURM_JOB_ID" "$SLURMD_NODENAME" <<'PY'
import json, sys
from pathlib import Path
out = {"task_id":"CUDA-32", "status":"fresh_process_reload_completed",
       "training_run":sys.argv[2], "adapter":sys.argv[3],
       "job_id":sys.argv[4], "node":sys.argv[5]}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY
