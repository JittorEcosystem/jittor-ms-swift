#!/usr/bin/env bash
#SBATCH --job-name=cuda28-torch-ref
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28/newrepo-test/logs/native-torch-ref-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28/newrepo-test/logs/native-torch-ref-%j.err

set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-28/newrepo-test"
BASE="$STATE/envs/formal-candidate"
PYTHON="$BASE/bin/python"
BASE_SITE="$BASE/lib/python3.11/site-packages"
NATIVE_TORCH="$STATE/tasks/CUDA-28/native-torch"
ARRAYS="$TASK/runs/real-dft-155418/real-dft-numeric-arrays.npz"
OUTPUT="$TASK/runs/native-torch-reference-${SLURM_JOB_ID}.json"

mkdir -p "$TASK/logs" "$(dirname "$OUTPUT")"
test -x "$PYTHON"
test -f "$NATIVE_TORCH/torch/__init__.py"
test -f "$ARRAYS"

export PYTHONPATH="$NATIVE_TORCH:$BASE_SITE"
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" "$TASK/native-reference/compare_dft_arrays_native_torch.py" "$ARRAYS" > "$OUTPUT"
sha256sum "$OUTPUT"
cat "$OUTPUT"
