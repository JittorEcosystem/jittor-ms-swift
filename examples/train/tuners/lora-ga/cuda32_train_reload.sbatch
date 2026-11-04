#!/usr/bin/env bash
#SBATCH --job-name=msw-c32-train
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-32/logs/train-%j.log
set -euo pipefail

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-32"
python="$state/env/bin/python"
swift=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/swift
source="$state/source/downstream"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
dataset=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
run="$state/output/train-$SLURM_JOB_ID"
output="$run/model"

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
export TMPDIR="$state/tmp/train-$SLURM_JOB_ID"
export CUDA32_AUDIT="$run/loraga-audit.json"
export CUDA32_PYTHON="$python" CUDA32_SWIFT="$swift"
mkdir -p "$run" "$TMPDIR"
cd "$TMPDIR"

finish() {
  status=$?
  "$python" - "$run/phase-receipt.json" "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$status" <<'PY'
import json,sys
json.dump({"task_id":"CUDA-32","job_id":sys.argv[2],"node":sys.argv[3],
           "phase":"public_loraga_training_and_fresh_process_reload",
           "exit_code":int(sys.argv[4]),"started_at":"recorded in Slurm log",
           "core_commit":"507742d6c03fcad9a8609d078811dc5c4f7eea00",
           "loraga_commit":"ac3de62cdb258bbefe4ce8466a278164f21672e0",
           "swift_commit":"ff5128777dd3dc5538f1a95fbcc29442c327d7d2"},
          open(sys.argv[1],"w"),indent=2)
PY
}
trap finish EXIT

sha256sum "$model/config.json" "$model/model.safetensors" "$model/tokenizer.json" "$dataset" \
  | tee "$run/assets.sha256"
MODEL="$model" DATASET="$dataset" OUTPUT_DIR="$output" CUDA32_AUDIT="$CUDA32_AUDIT" \
CUDA32_SWIFT="$swift" CUDA32_PYTHON="$python" \
bash "$source/examples/train/tuners/lora-ga/train.sh" 2>&1 | tee "$run/train.log"

adapter="$output/checkpoint-3/converted/default"
test -s "$adapter/adapter_config.json"
test -s "$adapter/adapter_model.safetensors"
sha256sum "$adapter/adapter_config.json" "$adapter/adapter_model.safetensors" \
  | tee "$run/adapter.sha256"

# A fresh process reloads the public converted adapter and consumes the same
# approved rows, without downloading the model or dataset.
"$python" "$swift" infer \
  --model "$model" --model_type qwen2 --template qwen \
  --adapters "$adapter" --infer_backend transformers \
  --val_dataset "$dataset" --stream false --max_new_tokens 4 \
  --torch_dtype float32 --device_map cuda:0 \
  2>&1 | tee "$run/reload.log"

"$python" - "$run/result.json" "$run" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[2])
audit=json.loads((run/"loraga-audit.json").read_text())
assert audit["completed_optimizer_steps"] == 3
assert audit["initialized_layer_count"] > 0
assert audit["changed_factor_count"] > 0
receipt={"task_id":"CUDA-32","status":"train_and_reload_completed",
         "audit":str(run/"loraga-audit.json"),
         "reload_log":str(run/"reload.log"),
         "adapter":str(run/"model"/"checkpoint-3"/"converted"/"default")}
(run/"result.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(receipt,indent=2))
PY
