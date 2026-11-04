#!/usr/bin/env bash
set -euo pipefail

: "${CUDA30_TASK_ROOT:?set CUDA30_TASK_ROOT}"
: "${CUDA30_REPO:?set CUDA30_REPO}"
: "${CUDA30_PYTHON:?set CUDA30_PYTHON}"
: "${CUDA30_SITE:?set CUDA30_SITE}"
: "${CUDA30_MODEL:?set CUDA30_MODEL}"
: "${CUDA30_DATA:?set CUDA30_DATA}"
: "${CUDA30_OPT:?set CUDA30_OPT to muon or muonclip}"
[[ "$CUDA30_OPT" == muon || "$CUDA30_OPT" == muonclip ]] || { echo "invalid optimizer" >&2; exit 2; }

TASK_CODE="$CUDA30_REPO/tools/task_muon"
RUN="$CUDA30_TASK_ROOT/runs/$CUDA30_OPT"
OUTPUT="$RUN/output"
mkdir -p "$RUN" "$OUTPUT" "$CUDA30_TASK_ROOT/cache/tmp-$SLURM_JOB_ID"
CUDA30_CACHE_ROOT="$CUDA30_TASK_ROOT/cache/cuda30-core507-cp311-cuda122-sm89"
mkdir -p "$CUDA30_CACHE_ROOT"
export PATH="$(dirname "$CUDA30_PYTHON"):$PATH"
export PATH="$(dirname "$CUDA30_NVCC"):$PATH"
export nvcc_path="$CUDA30_NVCC" JT_BUILD_NVCC_PATH="$CUDA30_NVCC"
export PYTHONPATH="$CUDA30_SITE"
export CUDA_VISIBLE_DEVICES=0
export HOME="$RUN/home" TMPDIR="$CUDA30_TASK_ROOT/cache/tmp-$SLURM_JOB_ID"
export JITTOR_HOME="$CUDA30_CACHE_ROOT/jittor"
export JITTOR_TORCH_CACHE_ROOT="$CUDA30_CACHE_ROOT/torch-shim"
export XDG_CACHE_HOME="$CUDA30_CACHE_ROOT/xdg"
export CUDA_CACHE_PATH="$CUDA30_CACHE_ROOT/cuda"
export TORCH_HOME="$CUDA30_CACHE_ROOT/torch"
export TORCH_EXTENSIONS_DIR="$CUDA30_CACHE_ROOT/torch-extensions"
export JITTOR_TORCH_EXTENSIONS_DIR="$CUDA30_CACHE_ROOT/jittor-torch-extensions"
export TRITON_HOME="$CUDA30_CACHE_ROOT/triton"
export TRITON_CACHE_DIR="$CUDA30_CACHE_ROOT/triton/cache"
export HF_HOME="$RUN/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0
export JT_USE_CUDA=1 JT_BUILD_CUDA_ARCHS=89 JT_USE_PARALLEL_OP_COMPILER=0 JT_CUDA_KERNEL_MATH=strict
export CUDA30_OUTPUT_DIR="$OUTPUT" CUDA30_MOONLIGHT_EXAMPLES="$CUDA30_TASK_ROOT/source/Moonlight/examples"
export CUDA30_OPTIMIZER="$CUDA30_OPT"

if [[ "${CUDA30_TEST_ONLY:-0}" == 1 ]]; then
  # Avoid source-tree *.egg-info shadowing the task overlay's VCS identity.
  cd "$CUDA30_TASK_ROOT"
  "$CUDA30_PYTHON" -m pytest -q -s \
    "$TASK_CODE/test_public_optimizer_sft.py::test_public_optimizer_sft[$CUDA30_OPT]"
  exit 0
fi

"$CUDA30_PYTHON" "$TASK_CODE/compare_fixed_gradient.py" \
  --algorithm "$CUDA30_OPT" --output-dir "$RUN/fixed-gradient"

COMMON=(
  --model "$CUDA30_MODEL"
  --dataset "$CUDA30_DATA"
  --tuner_type full
  --torch_dtype float32 --fp16 false --bf16 false
  --max_length 64 --max_steps 3
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1
  --learning_rate 1e-4 --weight_decay 0.01 --lr_scheduler_type constant --warmup_ratio 0
  --dataset_shuffle false --train_dataloader_shuffle false --dataset_num_proc 1
  --dataloader_num_workers 0 --gradient_checkpointing false
  --seed 0 --data_seed 0 --split_dataset_ratio 0
  --save_strategy steps --save_steps 3 --save_only_model true --save_total_limit 2
  --logging_steps 1 --report_to none --output_dir "$OUTPUT"
)
if [[ "$CUDA30_OPT" == muon ]]; then
  COMMON+=(--optimizer muon --local_repo_path "$CUDA30_TASK_ROOT/source/Moonlight")
else
  COMMON+=(--optimizer muonclip --optim_args 'qk_clip_tau=1.0,qk_clip_enabled=true')
fi
"$CUDA30_PYTHON" "$TASK_CODE/run_public_sft.py" \
  --runtime-report "$RUN/runtime-report.json" -- "${COMMON[@]}"

checkpoint="$($CUDA30_PYTHON - "$RUN/runtime-report.json" <<'PY'
import json, sys
files = json.load(open(sys.argv[1]))["checkpoint_files"]
matches = [p for p in files if p.endswith(".safetensors")]
if len(matches) != 1:
    raise SystemExit("expected exactly one full-model SafeTensors checkpoint, got {}".format(len(matches)))
print(matches[0])
PY
)"
env -u PYTHONPATH -u JITTOR_TORCH_SHIM \
  "$CUDA30_NATIVE_PYTHON" "$TASK_CODE/compare_checkpoint_weights.py" \
  --base "$CUDA30_MODEL/model.safetensors" \
  --checkpoint "$checkpoint" \
  --output "$RUN/weight-update.json"
