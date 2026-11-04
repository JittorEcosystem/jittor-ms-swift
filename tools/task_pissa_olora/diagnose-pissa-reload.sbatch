#!/usr/bin/env bash
#SBATCH --job-name=msw-c29-reloaddiag
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29/runs/slurm-%j.out
set -euo pipefail
TASK=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29
DOWNSTREAM="$TASK/source/downstream"
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
OUTPUT_ROOT="$TASK/runs/acceptance-154818/pissa"
DIAG="$TASK/runs/reload-diagnostic-$SLURM_JOB_ID"
PY="$TASK/venv/bin/python"
CACHE="$TASK/cache/jittor-507742d-sm89"
CORE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/core-vcs-source-507-depth1
mkdir -p "$DIAG" "$TASK/home" "$TASK/cache/xdg" "$TASK/cache/ccache"
export C29_DOWNSTREAM="$DOWNSTREAM" C29_MODEL="$MODEL" C29_OUTPUT_ROOT="$OUTPUT_ROOT"
export C29_DIAG_OUTPUT="$DIAG/diagnosis.json" C29_CORE_SOURCE_PATH="$CORE"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HOME="$TASK/home" TMPDIR="${SLURM_TMPDIR:-/tmp}/c29-reloaddiag-$SLURM_JOB_ID" XDG_CACHE_HOME="$TASK/cache/xdg"
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export JITTOR_HOME="$CACHE" CCACHE_DIR="$TASK/cache/ccache" CCACHE_NOHASHDIR=1
CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
export CUDA_HOME nvcc_path="$CUDA_HOME/bin/nvcc" JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0 DISABLE_MULTIPROCESSING=1
export MS_SWIFT_DELIVERY_RUNTIME=jittor
mkdir -p "$TMPDIR"
"$PY" "$TASK/runs/diagnose_pissa_reload.py" > "$DIAG/diagnosis.log" 2>&1
sha256sum "$DIAG/diagnosis.json" "$DIAG/diagnosis.log" > "$DIAG/SHA256SUMS"
printf 'CUDA29_RELOAD_DIAG_PASSED %s\n' "$SLURM_JOB_ID"
