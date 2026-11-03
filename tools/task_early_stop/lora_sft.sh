#!/usr/bin/env bash
set -euo pipefail

: "${MODEL:?Set MODEL to the already available local Qwen checkpoint}"
: "${TRAIN_DATA:?Set TRAIN_DATA to the fixed local Swift JSONL training sample}"
: "${EVAL_DATA:?Set EVAL_DATA to the fixed local Swift JSONL evaluation sample}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a task-specific output directory}"

# This uses the official public `swift sft` entry and Swift's mapped
# EarlyStopCallback. The callback compares best_metric with a strict
# greater-than/less-than test, so its effective minimum improvement threshold
# is exactly 0.0 (there is no nonzero min-delta option in this Swift version).
swift sft \
    --model "$MODEL" \
    --model_type qwen2 \
    --template qwen2_5 \
    --tuner_type lora \
    --dataset "$TRAIN_DATA" \
    --val_dataset "$EVAL_DATA" \
    --max_steps 12 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-3 \
    --lora_rank 8 \
    --lora_alpha 16 \
    --max_length 64 \
    --eval_strategy steps \
    --eval_steps 1 \
    --save_strategy steps \
    --save_steps 1 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --metric_for_best_model loss \
    --greater_is_better false \
    --load_best_model_at_end true \
    --early_stop_interval 1 \
    --max_grad_norm 1.0 \
    --output_dir "$OUTPUT_DIR" \
    --report_to none
