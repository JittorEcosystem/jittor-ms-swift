#!/usr/bin/env bash
set -euo pipefail

: "${MODEL:?set MODEL to the verified local Qwen2-0.5B model}"
: "${DATASET:?set DATASET to the verified four-row JSONL}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to a task-local output directory}"
: "${CUDA33_METRICS:?set CUDA33_METRICS to the task-local probe JSON path}"

"${SWIFT_CLI:-swift}" sft \
  --model "$MODEL" \
  --model_type qwen2 \
  --template qwen \
  --tuner_type llamapro \
  --llamapro_num_new_blocks 2 \
  --llamapro_num_groups 2 \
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
  --external_plugins "$(dirname "$0")/cuda33_probe.py" \
  --callbacks cuda33_llamapro_probe \
  --add_version false \
  --output_dir "$OUTPUT_DIR" \
  --report_to none
