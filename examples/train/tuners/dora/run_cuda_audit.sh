#!/usr/bin/env bash
set -euo pipefail
: "${CUDA15_ROOT:?set isolated task output root}"
: "${CUDA15_INPUT:?set verified locked fixture directory}"
: "${CUDA15_INITIAL_STATE:?set verified initial-step0.npz path}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODE=${1:?native or candidate}
case "$MODE" in native|candidate) ;; *) echo "invalid mode: $MODE" >&2; exit 2;; esac
MAX_STEPS=${CUDA15_MAX_STEPS:-8}
SAVE_STEPS=${CUDA15_SAVE_STEPS:-$MAX_STEPS}
LORA_DROPOUT=${CUDA15_LORA_DROPOUT:-0.05}
CALLBACKS=${CUDA15_CALLBACKS:-swift_dora_preclip_gradient}
[[ "$MAX_STEPS" =~ ^[1-9][0-9]*$ && "$SAVE_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid step count" >&2; exit 2; }
PY_VAR="CUDA15_${MODE^^}_PYTHON"
PY=${!PY_VAR:?set $PY_VAR to the isolated runtime Python}
RUN="$CUDA15_ROOT/$MODE"
EVIDENCE="$RUN/evidence"
mkdir -p "$RUN" "$EVIDENCE"
test -f "$CUDA15_INPUT/base/config.json"
test -f "$CUDA15_INPUT/train.jsonl"
test -f "$CUDA15_INITIAL_STATE"
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export DORA_EVIDENCE="$EVIDENCE" ADAPTER_INITIAL_STATE="$CUDA15_INITIAL_STATE"
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1
export HOME="$RUN/home" TMPDIR="${SLURM_TMPDIR:-/tmp}/cuda15-${SLURM_JOB_ID:-local}-$MODE" XDG_CACHE_HOME="$RUN/xdg"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
if [[ "$MODE" == candidate ]]; then
  export PYTHONPATH="${CUDA15_CANDIDATE_PYTHONPATH:?candidate source/runtime path required}"
  export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0 DISABLE_MULTIPROCESSING=1
  export JITTOR_HOME="${CUDA15_JITTOR_HOME:-$RUN/jittor-home}" CCACHE_DIR="${CUDA15_CCACHE_DIR:-$RUN/ccache}" CCACHE_NOHASHDIR=1
  export MS_SWIFT_DELIVERY_RUNTIME=jittor
else
  unset JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT JITTOR_TORCH_PROJECT_ROOT JITTOR_TORCH_RUNTIME_ROOT REAL_TORCH_SITE PYTHONPATH JITTOR_HOME CCACHE_DIR
  export MS_SWIFT_DELIVERY_RUNTIME=torch
fi
PORT=$((24000 + ${SLURM_JOB_ID:-1} % 10000))
LAUNCH_TARGET=(-m swift.cli.sft)
if [[ "$MODE" == candidate ]]; then LAUNCH_TARGET=("$SCRIPT_DIR/cuda_fallback_guard.py"); fi
exec "$PY" -m torch.distributed.run --nproc_per_node 1 --nnodes 1 --node_rank 0 --master_addr 127.0.0.1 --master_port "$PORT" "${LAUNCH_TARGET[@]}" \
 --external_plugins "$SCRIPT_DIR/cuda_audit_plugin.py" --callbacks "$CALLBACKS" \
 --model "$CUDA15_INPUT/base" --model_type llama --template default --tuner_type lora --lora_rank 8 --lora_alpha 16 --use_dora true --target_modules q_proj v_proj \
 --dataset "$CUDA15_INPUT/train.jsonl" --torch_dtype float32 --fp16 false --bf16 false --attn_impl eager --max_length 64 --max_steps "$MAX_STEPS" \
 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --learning_rate 0.001 --weight_decay 0.01 \
 --lora_dropout "$LORA_DROPOUT" \
 --adam_beta1 0.9 --adam_beta2 0.999 --adam_epsilon 1e-8 --optim adamw_torch_fused --lr_scheduler_type constant \
 --warmup_ratio 0 --gradient_checkpointing false --dataset_shuffle false --train_dataloader_shuffle false \
 --data_seed 1 --seed 0 --dataloader_num_workers 0 --split_dataset_ratio 0 --save_strategy steps --save_steps "$SAVE_STEPS" \
 --save_only_model false --save_total_limit 3 --logging_steps 1 --report_to none --add_version false --use_hf true \
 --output_dir "$RUN/output"
