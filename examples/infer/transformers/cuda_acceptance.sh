#!/bin/bash
# Submit only after board resource and first-JIT reservations have succeeded.
set -euo pipefail
: "${SLURM_JOB_ID:?Must run inside a Slurm CUDA allocation}"
state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$state/tasks/CUDA-02"
source="$state/source-audit/CUDA-02/checkout"
model="$state/models/qwen2.5-1.5b-instruct-3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34"
unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export TOKENIZERS_PARALLELISM=false HF_DEACTIVATE_ASYNC_LOAD=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JITTOR_ECOSYSTEM_TF32=0 OMP_NUM_THREADS=8
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
run="$task/output/$SLURM_JOB_ID"
mkdir -p "$run"
sides=(torch jittor)
if [[ ${1:-all} != all ]]; then
    [[ "$1" == torch || "$1" == jittor ]] || exit 2
    sides=("$1")
fi
for side in "${sides[@]}"; do
    export JITTOR_HOME="$task/cache/jittor"
    export JT_BUILD_CACHE_NAME=cuda-02-fp32
    export XDG_CACHE_HOME="$task/cache/xdg-$side" HF_HOME="$task/cache/hf-$side"
    export TMPDIR="$task/tmp/$side"
    mkdir -p "$TMPDIR"
    cd "$TMPDIR"
    "$task/envs/$side/bin/python" -u "$source/examples/infer/transformers/cuda_acceptance.py" worker \
        --backend "$side" --model "$model" --output "$run/$side" > "$run/$side.log" 2>&1
done
if [[ ${1:-all} == all ]]; then
    "$task/envs/torch/bin/python" "$source/examples/infer/transformers/cuda_acceptance.py" compare \
        --oracle "$run/torch" --candidate "$run/jittor" --output "$run/comparison.json"
fi
