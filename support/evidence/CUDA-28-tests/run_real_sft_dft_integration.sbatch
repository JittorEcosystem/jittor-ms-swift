#!/usr/bin/env bash
#SBATCH --job-name=cuda28-real-dft
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28/newrepo-test/logs/real-dft-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28/newrepo-test/logs/real-dft-%j.err

set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-28/newrepo-test"
SOURCE="$TASK/source"
RUN_DIR="$TASK/runs/real-dft-${SLURM_JOB_ID}"
BASE="$STATE/envs/formal-candidate"
PYTHON="$BASE/bin/python"
BASE_SITE="$BASE/lib/python3.11/site-packages"
CORE_SITE="$TASK/env/core-lock-c9c7b51e"
CHECKPOINT="$TASK/runs/dft-accept-155155/sft/v0-20261104-183453/checkpoint-4"
DATASET=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v4/train.jsonl

mkdir -p "$TASK/logs" "$RUN_DIR" "$TASK/tmp/${SLURM_JOB_ID}"
test -x "$PYTHON"
test -f "$CORE_SITE/jittor-2.0.2.dist-info/direct_url.json"
test -f "$CORE_SITE/jittor_compat-2.0.2.dist-info/direct_url.json"
test -f "$CHECKPOINT/model.safetensors"
test -f "$CHECKPOINT/tokenizer.json"
test "$(sha256sum "$DATASET" | awk '{print $1}')" = f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af

export PATH="$BASE/bin:$PATH"
export PYTHONPATH="$TASK/env:$SOURCE:$CORE_SITE:$BASE_SITE:$SOURCE/tools:$SOURCE/support/evidence/CUDA-28-tests"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export JITTOR_HOME="$TASK/cache/core-c9c7b51e-sm89/jittor"
export JITTOR_TORCH_CACHE_ROOT="$TASK/cache/core-c9c7b51e-sm89/torch-shim"
export JITTOR_TORCH_RUNTIME_ROOT="$TASK/cache/core-c9c7b51e-sm89/torch-runtime"
export XDG_CACHE_HOME="$TASK/cache/xdg" CCACHE_DIR="$TASK/ccache"
export JT_BUILD_CACHE_NAME=cuda28-newrepo-dft-c9c7b51e-sm89
export CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
export nvcc_path="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89 MAX_JOBS=1
export use_cuda=1 use_parallel_op_compiler=0 use_mpi=0 backend_fallback=error
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export CUDA28_CHECKPOINT="$CHECKPOINT" CUDA28_DATASET="$DATASET"
export CUDA28_ITEST_OUTPUT="$RUN_DIR/no-training-output"
export CUDA28_REAL_INTEGRATION_RECEIPT="$RUN_DIR/real-dft-receipt.json"
export CUDA28_NUMERIC_ARRAYS="$RUN_DIR/real-dft-numeric-arrays.npz"
export CUDA28_DFT_TRACE="$RUN_DIR/dft-dispatch.jsonl" CUDA28_DFT_PHASE=real-sft-integration
export TMPDIR="$TASK/tmp/${SLURM_JOB_ID}"
cp "$SOURCE/examples/train/full/cuda28_dft_trace.py" "$TASK/env/sitecustomize.py"

cd "$SOURCE"
set -o pipefail
"$PYTHON" -m pytest -q -s -p no:cacheprovider \
  --junitxml="$RUN_DIR/pytest-results.xml" \
  support/evidence/CUDA-28-tests/test_real_sft_dft_integration.py::test_real_checkpoint_runs_public_sft_dft_compute_loss \
  2>&1 | tee "$RUN_DIR/pytest.log"
echo CUDA28_REAL_SFT_DFT_INTEGRATION_PASSED
