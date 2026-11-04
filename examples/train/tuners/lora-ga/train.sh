#!/usr/bin/env bash
set -euo pipefail

: "${MODEL:?set MODEL to the verified local Qwen2-0.5B Base model}"
: "${DATASET:?set DATASET to the verified four-row JSONL}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to CUDA-32 task-local output}"
: "${CUDA32_AUDIT:?set CUDA32_AUDIT to the task-local probe JSON}"
: "${CUDA32_SWIFT:?set CUDA32_SWIFT to the pinned Swift entrypoint}"
: "${CUDA32_PYTHON:?set CUDA32_PYTHON to the isolated task Python}"

"$CUDA32_PYTHON" "$CUDA32_SWIFT" sft \
  --model "$MODEL" \
  --model_type qwen2 \
  --template qwen \
  --tuner_type lora \
  --tuner_backend peft \
  --init_weights lora-ga \
  --lora_rank 4 \
  --lora_alpha 8 \
  --lora_dropout 0 \
  --lora_ga_batch_size 2 \
  --lora_ga_iters 2 \
  --lora_ga_max_length 64 \
  --lora_ga_direction ArB2r \
  --lora_ga_scale stable \
  --lora_ga_stable_gamma 16 \
  --dataset "$DATASET" \
  --dataset_shuffle false \
  --train_dataloader_shuffle false \
  --split_dataset_ratio 0 \
  --torch_dtype float32 \
  --fp16 false \
  --bf16 false \
  --attn_impl eager \
  --max_length 64 \
  --max_steps 3 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 0.001 \
  --optim sgd \
  --save_strategy steps \
  --save_steps 3 \
  --save_total_limit 1 \
  --logging_steps 1 \
  --dataloader_num_workers 0 \
  --dataset_num_proc 1 \
  --load_from_cache_file false \
  --external_plugins "$(dirname "$0")/cuda32_probe.py" \
  --callbacks cuda32_loraga_probe \
  --add_version false \
  --output_dir "$OUTPUT_DIR" \
  --report_to none
