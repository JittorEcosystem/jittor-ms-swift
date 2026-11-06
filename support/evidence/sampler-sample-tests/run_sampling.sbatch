#!/usr/bin/env bash
#SBATCH --job-name=sample-local
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/SAMPLER-SAMPLE/logs/slurm-%j.out
set -euo pipefail

state=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/SAMPLER-SAMPLE
python=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/bin/python
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
source_dir="$state/source"
run_dir="$state/output/$SLURM_JOB_ID"

unset JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT JITTOR_TORCH_PROJECT_ROOT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export JITTOR_TORCH_SHIM=1 JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export backend_fallback=error use_cuda=1
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MAX_JOBS=4
export JITTOR_HOME="${SAMPLER_JITTOR_HOME:-$state/cache/jittor-$SLURM_JOB_ID}"
export JITTOR_TORCH_CACHE_ROOT="$state/cache/torch-shim"
export XDG_CACHE_HOME="$state/cache/xdg" HF_HOME="$state/cache/hf"
export TMPDIR="$state/tmp/$SLURM_JOB_ID"
export SAMPLER_SOURCE_DIR="$source_dir"
export SAMPLER_OUTPUT_DIR="$run_dir/sample"
export SAMPLER_MODEL="$model"
export SAMPLER_EXPECTED_TORCH_ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/lib/python3.11/site-packages
: "${SAMPLER_REPOSITORY_COMMIT:?pass exact source commit}"

mkdir -p "$state/logs" "$state/cache" "$state/tmp/$SLURM_JOB_ID" "$run_dir"
{
    echo "NODE=$SLURMD_NODENAME"
    echo "JOB_ID=$SLURM_JOB_ID"
    echo "REPOSITORY_COMMIT=$SAMPLER_REPOSITORY_COMMIT"
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
    sha256sum "$model/config.json" "$model/model.safetensors" "$model/tokenizer.json"
    "$python" - <<'PY'
from importlib import metadata as md
    for name in ("jittor", "jittor-compat", "jittor-ms-swift", "ms-swift", "transformers", "datasets", "pytest", "vllm"):
    try:
        print("PACKAGE", name, md.version(name))
    except md.PackageNotFoundError:
        print("PACKAGE", name, "NOT_INSTALLED")
PY
    sha256sum "$source_dir"/prompts.jsonl "$source_dir"/sampling-local.yaml "$source_dir"/run_sampling_case.py
} > "$run_dir/environment.log" 2>&1

cd "$source_dir"
"$python" -m pytest -q -s --junitxml="$run_dir/junit.xml" test_sampler_acceptance.py::test_swift_sampling_cuda_jsonl_contract > "$run_dir/sampling.log" 2>&1
cp "$run_dir/sample/sampling-receipt.json" "$run_dir/runner-receipt.json"
echo "SAMPLER_CASE_COMPLETED=1" >> "$run_dir/environment.log"
