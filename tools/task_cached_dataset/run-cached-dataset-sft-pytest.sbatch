#!/usr/bin/env bash
#SBATCH --job-name=msw-c19-cache-sft-pytest
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-19/logs/cache-sft-pytest-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-19/logs/cache-sft-pytest-%j.err

set -euo pipefail
STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-19"
TEST_DIR="$TASK/test-acceptance"
TOOLS_DIR="$TASK/tools/task_cached_dataset"
SOURCE_DIR="$TASK/source/formal-downstream-identity"
DOWNSTREAM_SITE="$TASK/envs/downstream-identity/lib/python3.11/site-packages"
RUN_DIR="$TASK/runs/test-cached-consumption-20261104"
PYTHON="$STATE/envs/formal-candidate/bin/python"
OVERLAY_SITE="$TASK/envs/formal-candidate-0a23/lib/python3.11/site-packages"
BASE_SITE="$STATE/envs/formal-candidate/lib/python3.11/site-packages"

mkdir -p "$TASK/logs" "$TASK/home" "$TASK/tmp" "$TASK/cache/core-0a23/xdg" "$RUN_DIR"
test -x "$PYTHON"
test -f "$OVERLAY_SITE/jittor-2.0.2.dist-info/direct_url.json"
test -f "$OVERLAY_SITE/jittor_compat-2.0.2.dist-info/direct_url.json"
test -f "$TASK/runs/test-acceptance-20261104-retry2/export/train/dataset_info.json" -o \
     -f "$TASK/runs/test-acceptance-20261104-retry2/export/train/state.json"
test -d /home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B

export PATH="$(dirname "$PYTHON"):$PATH"
export PYTHONPATH="$DOWNSTREAM_SITE:$TEST_DIR:$OVERLAY_SITE:$BASE_SITE"
export HOME="$TASK/home"
export TMPDIR="$TASK/tmp/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
export JITTOR_HOME="$TASK/cache/core-0a23/jittor"
export XDG_CACHE_HOME="$TASK/cache/core-0a23/xdg"
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JT_BUILD_CACHE_NAME=cuda19-cached-dataset-0a23
export JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

export CUDA19_MODEL_DIR=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
export CUDA19_CACHE_TRAIN="$TASK/runs/test-acceptance-20261104-retry2/export/train"
export CUDA19_TEST_OUTPUT_DIR="$RUN_DIR/sft"
export CUDA19_AUDIT_PLUGIN="$TOOLS_DIR/audit_plugin.py"
export CUDA19_DATASET_RECEIPT="$RUN_DIR/cache-consumption-dataset-receipt.json"
export CUDA19_TRAIN_RECEIPT="$RUN_DIR/cache-consumption-sft-receipt.json"
export CUDA19_SOURCE_ROOT="$BASE_SITE"
export CUDA19_DOWNSTREAM_SOURCE="$SOURCE_DIR"
export CUDA19_DOWNSTREAM_COMMIT="$(git -C "$SOURCE_DIR" rev-parse HEAD)"
export CUDA19_EXPECTED_SAMPLE_COUNT=4 CUDA19_MAX_STEPS=2
export CUDA19_DECLARED_CORE_PIN=0a23c2410cf3571e15200466b4caf4019f90d8cf
export CUDA19_ACTUAL_CORE_COMMIT=0a23c2410cf3571e15200466b4caf4019f90d8cf
export CUDA19_TEST_FILE="$TEST_DIR/test_cached_dataset_sft.py"
export CUDA19_TEST_LOG="$RUN_DIR/pytest.log"
export CUDA19_TEST_RECEIPT="$RUN_DIR/test-acceptance-audit.json"
export CUDA19_EXACT_TEST_COMMAND="pytest -q -p no:cacheprovider --junitxml=$RUN_DIR/pytest-results.xml $TEST_DIR/test_cached_dataset_sft.py::test_sft_consumes_exported_cached_dataset_and_saves_adapter"

sha256sum "$CUDA19_TEST_FILE" "$CUDA19_AUDIT_PLUGIN"
printf 'host=%s job=%s cache=%s model=%s\n' "$SLURMD_NODENAME" "$SLURM_JOB_ID" "$CUDA19_CACHE_TRAIN" "$CUDA19_MODEL_DIR"
"$PYTHON" "$TEST_DIR/run_cached_dataset_sft_pytest.py"
