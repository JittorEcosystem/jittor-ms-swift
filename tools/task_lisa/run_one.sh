#!/usr/bin/env bash
set -euo pipefail

runtime=${1:?runtime must be torch or jittor}
seed=${2:?seed must be 42, 43, or 44}
case "$runtime" in torch|jittor) ;; *) echo "invalid runtime: $runtime" >&2; exit 2 ;; esac
case "$seed" in 42|43|44) ;; *) echo "invalid seed: $seed" >&2; exit 2 ;; esac

state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$state/tasks/CUDA-14"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
dataset=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
python="$state/envs/oracle/bin/python"
if [[ "$runtime" == jittor ]]; then
  python="$state/envs/formal-candidate/bin/python"
  export JITTOR_HOME="$task/cache/candidate-jittor"
  export XDG_CACHE_HOME="$task/cache/candidate-xdg"
  export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
  export JT_BUILD_CACHE_NAME=cuda14-lisa-candidate
  export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
  export JITTOR_ECOSYSTEM_TF32=0
else
  unset JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT JITTOR_TORCH_PROJECT_ROOT
  export XDG_CACHE_HOME="$task/cache/oracle-xdg"
fi
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HOME="$task/home/$runtime"
scratch=${CUDA14_JOB_SCRATCH:-$task/tmp}
export TMPDIR="$scratch/tmp/$runtime-$SLURM_JOB_ID"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_DISABLED=true
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
runs_root=${CUDA14_RUNS_ROOT:-$task/runs}
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$runs_root" "$task/logs"

output="$runs_root/$runtime-seed$seed-job$SLURM_JOB_ID"
probe_args=()
if [[ -n "${CUDA14_PROBE_STEPS:-}" ]]; then
  probe_args+=(--steps "$CUDA14_PROBE_STEPS")
fi
if [[ "${CUDA14_CAPTURE_LAYER_OUTPUTS:-0}" == "1" ]]; then
  probe_args+=(--capture-layer-outputs)
fi
exec "$python" "$state/source-audit/CUDA-14/downstream/tools/task_lisa/public_sft_probe.py" \
  --runtime "$runtime" --model "$model" --dataset "$dataset" \
  --seed "$seed" --output "$output" "${probe_args[@]}"
