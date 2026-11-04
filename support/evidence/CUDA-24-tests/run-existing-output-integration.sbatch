#!/usr/bin/env bash
#SBATCH --job-name=cuda24-test-output-int
#SBATCH --partition=s2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-24/logs/output-integration-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-24/logs/output-integration-%j.err
set -euo pipefail
ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
PY="$ROOT/envs/formal-candidate/bin/python"
OUT="$ROOT/tasks/CUDA-24/output/153182"
MODEL="$ROOT/models/qwen2.5-1.5b-instruct-3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34"
SITE="$ROOT/envs/formal-candidate/lib/python3.11/site-packages"
OVERLAY="$ROOT/tasks/CUDA-24/envs/newrepo-f82913e-site"
REPO="$ROOT/source-audit/CUDA-24/downstream-vcs"
TEST="$ROOT/source-audit/CUDA-24/test_cuda24_early_stop_integration.py"
VERIFIER="$ROOT/source-audit/CUDA-24/verify_early_stop.py"
export PATH="$ROOT/envs/formal-candidate/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false HF_DEACTIVATE_ASYNC_LOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export JITTOR_TORCH_SKIP_EXT_BUILD=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JT_BUILD_CACHE_NAME=cuda-24-early-stop
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export JITTOR_HOME="$ROOT/tasks/CUDA-24/cache/jittor"
export XDG_CACHE_HOME="$ROOT/tasks/CUDA-24/cache/xdg"
export HF_HOME="$ROOT/tasks/CUDA-24/cache/hf"
export TMPDIR="$ROOT/tasks/CUDA-24/tmp/integration-$SLURM_JOB_ID"
export PYTHONPATH="$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
export CUDA24_ROOT="$ROOT" CUDA24_OUT="$OUT" CUDA24_MODEL="$MODEL"
export CUDA24_SITE="$SITE" CUDA24_OVERLAY="$OVERLAY" CUDA24_REPO_CHECKOUT="$REPO"
export CUDA24_VERIFIER="$VERIFIER"
export CUDA24_REPO_COMMIT=588465d3fab166839042f7ca5d5a10d6b64b1bab
export CUDA24_COMPAT_COMMIT=f82913e38fbf0487e64a898449a75e1021e520c4
export CUDA24_CORE_COMMIT=fa124604ffbca11ec2236b647d0725621d5b1298
mkdir -p "$TMPDIR"
cd "$ROOT"
sha256sum "$TEST" "$VERIFIER" "$SITE/swift/callbacks/early_stop.py"
nvidia-smi --query-gpu=name,uuid --format=csv
"$PY" -u -m pytest -q -s "$TEST::test_cuda24_retained_early_stop_output_and_installed_package"
