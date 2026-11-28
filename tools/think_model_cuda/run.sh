#!/usr/bin/env bash
set -euo pipefail

backend=${1:?Pass pytorch or jittor}
recipe=${2:?Pass an official recipe name}
source_tree=${3:?Pass the Swift Git checkout}
export output_dir=${4:?Pass a backend-specific output directory}
case "$backend" in pytorch|jittor) ;; *) exit 2 ;; esac
case "$recipe" in qwen3_demo1|qwen3_demo2|deepseek_r1) ;; *) exit 2 ;; esac

export assigned_gpu=${CUDA_VISIBLE_DEVICES:?Run inside a one-GPU allocation}
tool_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
revision=ff5128777dd3dc5538f1a95fbcc29442c327d7d2
official=$(mktemp)
trap 'rm -f "$official"' EXIT
git -C "$source_tree" show "$revision:examples/train/think_model/$recipe.sh" > "$official"

python -c 'from liger_kernel.transformers import _apply_liger_kernel_to_instance'
unset TQDM_DISABLE
swift() {
    [[ $1 == sft ]]
    shift
    export CUDA_VISIBLE_DEVICES="$assigned_gpu"
    python -u "$tool_dir/train.py" "$backend" "$recipe" "$@" \
        --dataloader_num_workers 0 --split_dataset_ratio 0.01 \
        --max_steps 3 --save_steps 3 --eval_steps 3 --logging_steps 1 \
        --disable_tqdm true --output_dir "$output_dir"
}
source "$official"
