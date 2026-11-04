#!/usr/bin/env bash
#SBATCH --job-name=msw-c32-e2e-accept
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-32/logs/e2e-accept-%j.log
set -euo pipefail

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-32"
python="$state/env/bin/python"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
dataset=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
run="$state/output/train-154890"
source="$state/source/downstream"

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0
export JT_CUDA_KERNEL_MATH=strict JT_BUILD_CACHE_NAME=cuda32-loraga JITTOR_TORCH_SKIP_EXT_BUILD=1
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
source "$state/cache/build-env.sh"
export XDG_CACHE_HOME="$state/cache/xdg" HF_HOME="$state/cache/hf"
export TMPDIR="$state/tmp/e2e-accept-$SLURM_JOB_ID"
export CUDA32_TRAIN_RUN="$run" CUDA32_MODEL="$model" CUDA32_DATASET="$dataset"
export CUDA32_SWIFT="$base/envs/formal-candidate/bin/swift"
export CUDA32_ACCEPTANCE_RECEIPT="$state/output/pytest-acceptance-$SLURM_JOB_ID/receipt.json"

mkdir -p "$state/output/pytest-acceptance-$SLURM_JOB_ID" "$TMPDIR"
cd "$source/examples/train/tuners/lora-ga"
printf 'SOURCE_SHA=%s\n' "$(git -C "$source" rev-parse HEAD)"
printf 'CORE_SHA=507742d6c03fcad9a8609d078811dc5c4f7eea00\nSWIFT_SHA=ff5128777dd3dc5538f1a95fbcc29442c327d7d2\nLORAGA_SHA=ac3de62cdb258bbefe4ce8466a278164f21672e0\n'
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
sha256sum test_cuda32_loraga_e2e.py cuda32_runtime_wrapper.py "$run/loraga-audit.json" \
  "$run/model/initial_model/adapter_model.safetensors" \
  "$run/model/checkpoint-3/adapter_model.safetensors" \
  "$run/model/checkpoint-3/converted/default/adapter_model.safetensors"
set -o pipefail
"$python" -m pytest -vv -s test_cuda32_loraga_e2e.py::test_saved_loraga_factors_and_fresh_process_reload \
  2>&1 | tee "$state/output/pytest-acceptance-$SLURM_JOB_ID/pytest.log"
sha256sum "$state/output/pytest-acceptance-$SLURM_JOB_ID/pytest.log" \
  "$state/output/pytest-acceptance-$SLURM_JOB_ID/receipt.json"
