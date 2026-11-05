#!/usr/bin/env bash
#SBATCH --job-name=c16-neftune-pytest
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-16/logs/public-neftune-pytest-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-16/logs/public-neftune-pytest-%j.err
set -euo pipefail

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$base/tasks/CUDA-16"
source="$base/source-audit/CUDA-16/downstream-pytest"
python="$base/envs/formal-candidate/bin/python"
candidate_site="$task/envs/c16-patched-site"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
dataset="$base/source-audit/CUDA-16/downstream/train.jsonl"
output="$task/test-acceptance/$SLURM_JOB_ID/candidate"
permit="$task/runs/.jit-permit-$SLURM_JOB_ID"
expected=ec960052ce9321bb43b81275e1c504439acca0ab

test -x "$python" && test -d "$candidate_site" && test -d "$model" && test -f "$dataset"
test "$(git -C "$source" rev-parse HEAD)" = "$expected"
test -z "$(git -C "$source" status --porcelain)"
mkdir -p "$task/logs" "$task/test-acceptance/$SLURM_JOB_ID" "$task/tmp/$SLURM_JOB_ID"
unset JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89 MAX_JOBS=1
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export JITTOR_HOME="$task/cache/jittor" HOME="$task/home-pytest"
export XDG_CACHE_HOME="$task/cache/xdg" HF_HOME="$task/cache/hf" TMPDIR="$task/tmp/$SLURM_JOB_ID"
export JT_BUILD_CACHE_NAME=cuda-16-neftune
export PYTHONPATH="$candidate_site" JITTOR_TORCH_SHIM=1
export CUDA16_RUN_NEFTUNE_CUDA=1 CUDA16_MODEL="$model" CUDA16_DATASET="$dataset"
export CUDA16_OUTPUT="$output" CUDA16_TEST_TIMEOUT_SECONDS=1800 CUDA16_SOURCE_COMMIT="$expected"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

echo "CUDA16_PUBLIC_NEFTUNE_PYTEST_WAITING_FOR_JIT job=$SLURM_JOB_ID node=$SLURMD_NODENAME source=$expected"
deadline=$((SECONDS + 300))
while [[ ! -e "$permit" ]]; do
  (( SECONDS < deadline )) || { echo "timed out waiting for JIT permit" >&2; exit 124; }
  sleep 2
done
rm -f "$permit"
date -u
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
sha256sum "$source/tests/test_public_neftune_cuda.py" "$source/examples/train/tuners/neftune/neftune_acceptance.py" "$source/support/training-protocol.json" "$dataset" "$model/config.json" "$model/model.safetensors"
cd "$source"
"$python" -m pytest -q -p no:cacheprovider tests/test_public_neftune_cuda.py
test -s "$output/measurement.json" && test -s "$output/measurement.npz"
echo "CUDA16_PUBLIC_NEFTUNE_PYTEST_PASS job=$SLURM_JOB_ID"
