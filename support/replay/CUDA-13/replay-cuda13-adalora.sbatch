#!/usr/bin/env bash
#SBATCH --job-name=c13-adalora-replay
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:50:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-13/logs/adalora-replay-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-13/logs/adalora-replay-%j.err
set -euo pipefail

: "${CUDA13_REPLAY:?Set CUDA13_REPLAY=1 to explicitly run this three-step replay}"
test "$CUDA13_REPLAY" = 1

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$base/tasks/CUDA-13"
bundle="$(cd "$(dirname "$0")" && pwd)"
python="$task/venv-integration-e941/bin/python"
model="$base/models/qwen2.5-1.5b-instruct-3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34"
dataset="$task/runs/qwen25-adalora-l3-v4-fixedcore-151750/fixed-train.jsonl"
initial="$task/runs/qwen25-adalora-l3-v4-fixedcore-151750/seed0-torch.npz"
upstream="$base/sources/swift-git-ff512877"
wheel="$base/source-audit/formal-wheels/ms_swift-4.5.2-py3-none-any.whl"
output="$task/test-acceptance/replay-$SLURM_JOB_ID/seed0-jittor.npz"
permit="$task/runs/.jit-permit-$SLURM_JOB_ID"

test -x "$python" && test -d "$model" && test -f "$dataset" && test -f "$initial"
test -d "$upstream" && test -f "$wheel"
test "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["framework_source_commit"])' "$bundle/support/training-protocol.json")" = e94112cdadc1e73a797519d85ddbde066c2938f9
(cd "$bundle" && sha256sum -c SHA256SUMS)
mkdir -p "$task/logs" "$(dirname "$output")" "$task/cache/pytest-e941" "$task/tmp/replay-$SLURM_JOB_ID"

unset JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT PYTHONPATH PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export JITTOR_TORCH_SHIM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export JT_USE_CUDA=1 use_cuda=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89 MAX_JOBS=1
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export JITTOR_HOME="$task/cache/pytest-e941" HOME="$task/home-pytest"
export XDG_CACHE_HOME="$task/cache/xdg-pytest" TMPDIR="$task/tmp/replay-$SLURM_JOB_ID"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export JITTOR_CANDIDATE_PYTHON="$python" CUDA13_RUN_ADALORA_CUDA=1
export CUDA13_MODEL="$model" CUDA13_DATASET="$dataset" CUDA13_NATIVE_INITIAL_STATE="$initial"
export CUDA13_SWIFT_SOURCE="$upstream" CUDA13_SWIFT_WHEEL="$wheel" CUDA13_OUTPUT="$output"
export CUDA13_TEST_TIMEOUT_SECONDS=2400

echo "CUDA13_ADALORA_REPLAY_WAITING_FOR_JIT job=$SLURM_JOB_ID node=$SLURMD_NODENAME bundle=$bundle"
deadline=$((SECONDS + 300))
while [[ ! -e "$permit" ]]; do
  (( SECONDS < deadline )) || { echo "timed out waiting for JIT permit" >&2; exit 124; }
  sleep 2
done
rm -f "$permit"
date -u
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
sha256sum "$bundle/tests/test_public_adalora_cuda.py" "$bundle/support/training-protocol.json" "$dataset" "$initial" "$model/config.json"
cd "$bundle"
"$python" -m pytest -q -p no:cacheprovider tests/test_public_adalora_cuda.py
test -s "$output" && test -s "${output%.npz}.json"
echo "CUDA13_ADALORA_REPLAY_PASS job=$SLURM_JOB_ID"
