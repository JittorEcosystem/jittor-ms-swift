#!/usr/bin/env bash
#SBATCH --job-name=msw-c14-lisa-identity
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/test-acceptance-identity-20261104/slurm-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-14/test-acceptance-identity-20261104/slurm-%j.err

set -euo pipefail

state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
task="$state/tasks/CUDA-14"
source="$task/test-source-identity-20261104"
downstream_source="$task/downstream-vcs-20261104"
downstream_target="$task/downstream-targets/$SLURM_JOB_ID"
downstream_commit=529c6a8cdcb98a9bf3b8411291fc048ed350f5a1
python="$state/envs/formal-candidate-rsqrt-CUDA14/bin/python"
scratch="${SLURM_TMPDIR:-/tmp/$USER/cuda14-lisa-test-$SLURM_JOB_ID}"
test_root="$task/test-acceptance-identity-20261104"
test_output="$test_root/run-$SLURM_JOB_ID"

mkdir -p "$scratch/tmp" "$test_root" "$task/home/jittor" "$task/cache/candidate-xdg"
free_bytes=$(df -PB1 "$scratch" | awk 'NR==2 {print $4}')
if (( free_bytes < 40 * 1024 * 1024 * 1024 )); then
  echo "Insufficient scratch: ${free_bytes} bytes available; need at least 40 GiB" >&2
  exit 73
fi

export JITTOR_TORCH_SHIM=1
export JITTOR_HOME="$task/cache/candidate-jittor"
export XDG_CACHE_HOME="$task/cache/candidate-xdg"
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89 MAX_JOBS=1
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export JITTOR_ECOSYSTEM_TF32=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HOME="$task/home/jittor" TMPDIR="$scratch/tmp"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_DISABLED=true
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA14_LISA_TEST_SOURCE="$source"
export CUDA14_LISA_TEST_OUTPUT="$test_output"
export CUDA14_LISA_TEST_REFERENCE="$task/runs/torch-seed42-job152248"
export CUDA14_LISA_TEST_MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
export CUDA14_LISA_TEST_DATASET=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
export CUDA14_LISA_DOWNSTREAM_SOURCE="$downstream_source"
export CUDA14_LISA_DOWNSTREAM_TARGET="$downstream_target"
export CUDA14_LISA_DOWNSTREAM_COMMIT="$downstream_commit"

test ! -e "$downstream_target"
mkdir -p "$downstream_target"
"$python" -m pip install --no-index --no-deps --no-build-isolation \
  --target "$downstream_target" "git+file://${downstream_source}@${downstream_commit}"
export PYTHONPATH="$downstream_target${PYTHONPATH:+:$PYTHONPATH}"

cd "$source"
printf 'CUDA14_LISA_TEST_START job=%s node=%s source=%s output=%s\n' \
  "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$source" "$test_output"
"$python" -m pytest -q -p no:cacheprovider --confcutdir="$source" \
  "$source/test_public_lisa_sft.py::test_public_lisa_sft_seed42_three_steps_against_native"
sha256sum "$test_output/candidate-seed42/run.json" \
  "$test_output/comparison-seed42.json" \
  "$test_output/source-identity.json" \
  "$test_output/logs/probe.stdout.log" "$test_output/logs/probe.stderr.log" \
  "$test_output/logs/compare.stdout.log" "$test_output/logs/compare.stderr.log"
printf 'CUDA14_LISA_TEST_PASS job=%s node=%s output=%s\n' \
  "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$test_output"
