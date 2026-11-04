#!/usr/bin/env bash
set -euo pipefail

# Minimal single-GPU execution of the official DFT full-SFT recipe.
# Official source: https://github.com/modelscope/ms-swift/blob/main/examples/train/full/dft.sh
# Only model, dataset and resource scale are narrowed to the approved local fixture.
: "${DFT_MODEL:?set DFT_MODEL to the existing local Qwen2-0.5B cache}"
: "${DFT_DATASET:?set DFT_DATASET to the fixed four-row JSONL}"
: "${DFT_OUTPUT_DIR:?set DFT_OUTPUT_DIR to a fresh task output directory}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
swift sft \
    --model "$DFT_MODEL" \
    --tuner_type full \
    --dataset "$DFT_DATASET" \
    --load_from_cache_file true \
    --torch_dtype bfloat16 \
    --enable_dft_loss true \
    --num_train_epochs 1 \
    --max_steps 4 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 5e-5 \
    --save_strategy steps \
    --save_steps 1 \
    --save_total_limit 1 \
    --logging_steps 1 \
    --report_to none \
    --max_length 64 \
    --output_dir "$DFT_OUTPUT_DIR" \
    --warmup_ratio 0 \
    --dataloader_num_workers 0 \
    --seed 42
