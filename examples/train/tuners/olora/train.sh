#!/usr/bin/env bash
set -euo pipefail
: "${C29_ROOT:?set CUDA-29 output root}"
: "${C29_MODEL:?set verified local Qwen2 model}"
: "${C29_DATA:?set verified four-row JSONL}"
: "${C29_PYTHON:?set task-local Python}"
: "${C29_CACHE:?set fixed task JIT cache}"
: "${C29_CORE_SOURCE_PATH:?set verified core source tree}"
: "${C29_SWIFT_SOURCE:?set pinned Swift source tree}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
RUN="$C29_ROOT"
mkdir -p "$RUN"
export C29_TASK_ROOT="${C29_TASK_ROOT:-$C29_ROOT}"
export C29_ALGORITHM=olora C29_EVIDENCE="$RUN/evidence"
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1
export HOME="$C29_TASK_ROOT/home" XDG_CACHE_HOME="$C29_TASK_ROOT/cache/xdg" TMPDIR="${SLURM_TMPDIR:-/tmp}/cuda29-${SLURM_JOB_ID:-local}-$C29_ALGORITHM"
export JITTOR_HOME="$C29_CACHE" C29_CORE_SOURCE_PATH="$C29_CORE_SOURCE_PATH" C29_SWIFT_SOURCE="$C29_SWIFT_SOURCE" CCACHE_DIR="$C29_TASK_ROOT/cache/ccache" CCACHE_NOHASHDIR=1
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0 DISABLE_MULTIPROCESSING=1 MS_SWIFT_DELIVERY_RUNTIME=jittor
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$CCACHE_DIR"
exec "$C29_PYTHON" "$REPO_ROOT/tools/task_pissa_olora/run_sft_cuda.py" --runtime-report "$RUN/runtime.json" \
  --external_plugins "$REPO_ROOT/tools/task_pissa_olora/audit_plugin.py" --callbacks c29_init_adapter_audit \
  --model "$C29_MODEL" --model_type qwen2 --template qwen \
  --dataset "$C29_DATA" --tuner_type lora --init_weights olora \
  --torch_dtype float32 --fp16 false --bf16 false --attn_impl sdpa \
  --lora_rank 4 --lora_alpha 8 --lora_dropout 0 --target_modules q_proj k_proj v_proj o_proj \
  --max_length 128 --max_steps 3 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
  --learning_rate 1e-3 --weight_decay 0 --lr_scheduler_type constant --warmup_ratio 0 \
  --gradient_checkpointing false --dataset_shuffle false --train_dataloader_shuffle false \
  --data_seed 42 --seed 42 --dataloader_num_workers 0 --dataset_num_proc 1 --split_dataset_ratio 0 \
  --save_strategy steps --save_steps 3 --save_total_limit 1 --save_only_model true \
  --logging_steps 1 --report_to none --add_version false --use_hf true --output_dir "$RUN/output"
