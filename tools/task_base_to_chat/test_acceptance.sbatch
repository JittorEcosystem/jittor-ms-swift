#!/usr/bin/env bash
#SBATCH --job-name=msw-cuda26-tests
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-26/logs/test-acceptance-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-26/logs/test-acceptance-%j.err
set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-26"
SRC="$STATE/source-audit/CUDA-26/downstream"
BASE="$STATE/envs/formal-candidate"
OVERLAY="$TASK/envs/formal-candidate-f829"
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
CORE_COMMIT=f82913e38fbf0487e64a898449a75e1021e520c4
RUN_NAME="test-acceptance-$SLURM_JOB_ID"
RUN="$TASK/runs/$RUN_NAME"
CACHE="$TASK/cache/jittor-f829-cp311-cu122-sm89"

mkdir -p "$RUN" "$TASK/tmp/$SLURM_JOB_ID"
export HOME="$TASK/home" TMPDIR="$TASK/tmp/$SLURM_JOB_ID"
export PATH="$OVERLAY/lib/bin:$BASE/bin:$PATH"
export PYTHONPATH="$OVERLAY/lib/python3.11/site-packages:$BASE/lib/python3.11/site-packages:$SRC/tools/task_base_to_chat:$SRC/tools/training:$SRC/tools:$SRC/upstream/snapshot"
export JITTOR_ECOSYSTEM_PACKAGE_SITE="$OVERLAY/lib/python3.11/site-packages"
export JITTOR_HOME="$CACHE/jittor" XDG_CACHE_HOME="$CACHE/xdg"
export JITTOR_TORCH_CACHE_ROOT="$CACHE/shim" JITTOR_TORCH_RUNTIME_ROOT="$CACHE/runtime"
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JT_BUILD_CACHE_NAME=cuda26-f829-qwen2-base-sft
export JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DEACTIVATE_ASYNC_LOAD=1 WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export CUDA26_TASK_DIR="$TASK" CUDA26_MODEL_DIR="$MODEL" CUDA26_TEST_RUN_NAME="$RUN_NAME"
export CUDA26_LABELS_RECEIPT="$RUN/actual-labels.jsonl"
export CUDA26_GENERATION_RECEIPT="$RUN/raw-generation-token-ids.jsonl"

test -f "$TASK/input/train.jsonl" && test -f "$TASK/input/eval.jsonl"
test -f "$MODEL/config.json" && test -f "$MODEL/model.safetensors"
test -x "$nvcc_path"
test "$(git -C "$STATE/source-audit/CUDA-26/core.git" rev-parse HEAD)" = "$CORE_COMMIT"
test -n "${CUDA26_EXPECTED_REPO_COMMIT:-}"
test "$(git -C "$SRC" rev-parse HEAD)" = "$CUDA26_EXPECTED_REPO_COMMIT"
cd "$SRC"
"$BASE/bin/python" -m pytest \
  -p cuda26_test_adapter \
  upstream/snapshot/tests/train/test_sft.py::test_lora_sft_minimal \
  upstream/snapshot/tests/train/test_sft.py::test_predict_with_generate \
  -vv --tb=short --capture=tee-sys 2>&1 | tee "$RUN/pytest.log"
echo "CUDA26_TEST_ACCEPTANCE_PASSED run=$RUN core=$CORE_COMMIT"
