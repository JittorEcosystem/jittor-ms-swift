#!/usr/bin/env bash
#SBATCH --job-name=msw-c29-train
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29/runs/slurm-%j.out
set -euo pipefail
ALGORITHM=${1:?pass pissa or olora}
[[ "$ALGORITHM" == pissa || "$ALGORITHM" == olora ]] || { echo "invalid algorithm" >&2; exit 2; }
TASK=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29
DOWNSTREAM="$TASK/source/downstream"
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
DATA=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
PY="$TASK/venv/bin/python"
CACHE="$TASK/cache/jittor-507742d-sm89"
RUN="$TASK/runs/$ALGORITHM-$SLURM_JOB_ID"
mkdir -p "$RUN" "$TASK/home" "$TASK/cache/xdg"
sha256sum "$MODEL/model.safetensors" | grep -q '^9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad '
sha256sum "$DATA" | grep -q '^f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af '
export C29_ROOT="$RUN" C29_TASK_ROOT="$TASK/runs" C29_MODEL="$MODEL" C29_DATA="$DATA" C29_PYTHON="$PY" C29_CACHE="$CACHE"
export CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1
export HOME="$TASK/home" TMPDIR="${SLURM_TMPDIR:-/tmp}/c29-$SLURM_JOB_ID" XDG_CACHE_HOME="$TASK/cache/xdg"
CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
export JITTOR_HOME="$CACHE" C29_CORE_SOURCE_PATH=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/core-vcs-source-507-depth1 C29_SWIFT_SOURCE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/sources/swift-git-ff512877 CCACHE_DIR="$TASK/cache/ccache" CCACHE_NOHASHDIR=1
export C29_CUPY_WHEEL_ROOT="$TASK/dependencies/cupy-cuda12x-13.6.0"
export CUDA_HOME nvcc_path="$CUDA_HOME/bin/nvcc" JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0 DISABLE_MULTIPROCESSING=1 MS_SWIFT_DELIVERY_RUNTIME=jittor
mkdir -p "$TMPDIR" "$CCACHE_DIR"
"$DOWNSTREAM/examples/train/tuners/$ALGORITHM/train.sh"
ADAPTER="$RUN/output/checkpoint-3/converted/default"
test -f "$ADAPTER/adapter_config.json"
test -f "$RUN/evidence/probe-inputs.npz"
test -f "$RUN/evidence/final-logits.npz"
"$PY" "$DOWNSTREAM/tools/task_pissa_olora/reload_adapter.py" \
  --model "$MODEL" --adapter "$ADAPTER" --probe-inputs "$RUN/evidence/probe-inputs.npz" \
  --expected-logits "$RUN/evidence/final-logits.npz" --output "$RUN/reload.json"
printf '{"algorithm":"%s","slurm_job_id":"%s","status":"passed","adapter":"%s"}\n' "$ALGORITHM" "$SLURM_JOB_ID" "$ADAPTER" > "$RUN/phase.json"
