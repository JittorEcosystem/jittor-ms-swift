#!/bin/bash
# Real checkpoint/tokenizer checks plus fresh-process CUDA reload integration.
# This is a new downstream regression suite, not an upstream Swift test.
#SBATCH --job-name=msw-c23-token-it
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --gres=gpu:1
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-23/logs/slurm-%j.out

set -euo pipefail
: "${SLURM_JOB_ID:?Must run inside a Slurm allocation}"
: "${SLURMD_NODENAME:?Must run on a Slurm compute node}"

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-23"
source="$base/source-audit/CUDA-23/downstream"
candidate_python="$state/venv/bin/python"
framework_site="$state/venv/lib/python3.11/site-packages"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
inputs="$state/inputs"
train_run="$state/output/152671/train/v0-20261104-004738"
test_file="$source/tests/test_cuda23_special_tokens_integration.py"
runner="$source/tools/training/run_swift_cli_cuda.py"
run="$state/output/$SLURM_JOB_ID"

test -x "$candidate_python"
test -d "$model"
test -s "$train_run/checkpoint-1/adapter_model.safetensors"
test -s "$train_run/checkpoint-2/adapter_model.safetensors"
test -s "$inputs/tokens.txt"
test -s "$test_file"
test -s "$runner"

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT
unset NPROC_PER_NODE NNODES NODE_RANK MASTER_ADDR MASTER_PORT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HOME="$state/cache/home" TORCH_HOME="$state/cache/torch"
export JITTOR_HOME="$state/cache/jittor" XDG_CACHE_HOME="$state/cache/xdg"
export HF_HOME="$state/cache/hf" TMPDIR="$state/tmp/$SLURM_JOB_ID"
export JT_BUILD_CACHE_NAME=cuda-23-special-token-08f2f16
export PYTHONPATH="$framework_site:$source/tools/training:$source/tools"
export JITTOR_ECOSYSTEM_PACKAGE_SITE="$framework_site"
export CUDA23_MODEL_DIR="$model"
export CUDA23_TOKEN_FILE="$inputs/tokens.txt"
export CUDA23_CHECKPOINT1="$train_run/checkpoint-1"
export CUDA23_CHECKPOINT2="$train_run/checkpoint-2"
export CUDA23_SWIFT_RUNNER="$runner"
export CUDA23_INTEGRATION_OUTPUT_DIR="$run/integration"

mkdir -p "$run" "$TMPDIR" "$state/logs"
echo "CUDA23_INTEGRATION_TEST_START job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
date -u
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
git -C "$source" rev-parse HEAD
git -C "$state/vcs/jittor-0a23" rev-parse HEAD
sha256sum "$test_file" "$runner" "$model/config.json" "$model/tokenizer.json" "$inputs/tokens.txt"
cd "$source"
"$candidate_python" -m pytest -vv -ra "$test_file" 2>&1 | tee "$run/pytest.log"
echo CUDA23_SPECIAL_TOKEN_INTEGRATION_TESTS_PASSED
