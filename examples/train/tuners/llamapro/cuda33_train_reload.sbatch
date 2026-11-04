#!/usr/bin/env bash
#SBATCH --job-name=msw-c33-train
#SBATCH --partition=s1
#SBATCH --nodelist=cscg-qh04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-33/logs/train-%j.log
set -euo pipefail

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-33"
source="$base/source-audit/CUDA-33/downstream"
example="$source/examples/train/tuners/llamapro"
python="$base/envs/formal-candidate/bin/python"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
dataset=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
run="$state/output/$SLURM_JOB_ID"

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export JITTOR_HOME="$state/cache/fa124-f829-cp311-cuda12.2-sm89"
export JITTOR_TORCH_CACHE_ROOT="$state/cache/torch-shim"
export XDG_CACHE_HOME="$state/cache/xdg" HF_HOME="$state/cache/hf"
export TMPDIR="$state/tmp/train-$SLURM_JOB_ID"
export JT_BUILD_CACHE_NAME=cuda-33-llamapro
export PYTHONPATH="$state/envs/cuda33-site"
export MODEL="$model" DATASET="$dataset" OUTPUT_DIR="$run/trainer" CUDA33_METRICS="$run/metrics.json"
export SWIFT_CLI="$base/envs/formal-candidate/bin/swift"
mkdir -p "$run" "$TMPDIR"
cd "$TMPDIR"

sha256sum "$model/config.json" "$model/model.safetensors" "$model/tokenizer.json" "$dataset" | tee "$run/assets.sha256"
bash "$example/train.sh" 2>&1 | tee "$run/train.log"
test -s "$CUDA33_METRICS"
adapter="$OUTPUT_DIR/checkpoint-3/default"
test -s "$adapter/adapter_config.json"
test -s "$adapter/adapter_model.safetensors"

# A separate Swift inference process must reconstruct the expanded adapter.
"$base/envs/formal-candidate/bin/swift" infer \
  --model "$model" --model_type qwen2 --template qwen \
  --adapters "$adapter" --val_dataset "$dataset" \
  --infer_backend transformers --stream false --max_new_tokens 8 \
  --result_path "$run/reloaded-predictions.jsonl" \
  2>&1 | tee "$run/reload.log"
test -s "$run/reloaded-predictions.jsonl"
python3 - "$run/result.json" "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$adapter" <<'PY'
import json,sys
json.dump({"job_id":sys.argv[2],"node":sys.argv[3],"stage":"public_three_step_sft_and_fresh_process_reload","exit_code":0,"adapter_dir":sys.argv[4],"reload_result":"reloaded-predictions.jsonl"},open(sys.argv[1],"w"),indent=2)
PY
echo CUDA33_TRAIN_AND_RELOAD_PASSED
