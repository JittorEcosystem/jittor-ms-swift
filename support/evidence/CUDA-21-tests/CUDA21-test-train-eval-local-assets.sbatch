#!/usr/bin/env bash
#SBATCH --job-name=msw-c21-test-audit
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/runs/test-acceptance-%j.out
set -euo pipefail
TASK=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21
DOWNSTREAM=$TASK/downstream-latest
CORE=$TASK/core-fix
VENV=$TASK/venv
RUN=$TASK/runs/test-acceptance-$SLURM_JOB_ID
CACHE=$TASK/cache/jittor-f829-507
mkdir -p "$RUN" "$TASK/tmp/$SLURM_JOB_ID" "$TASK/cache/xdg" "$TASK/cache/modelscope/sdk" "$TASK/cache/evalscope" "$TASK/cache/hf"
exec > >(tee -a "$RUN/job.log") 2>&1
export HOME=$TASK/home XDG_CACHE_HOME=$TASK/cache/xdg MODELSCOPE_CACHE=$TASK/cache/modelscope/sdk EVALSCOPE_CACHE=$TASK/cache/evalscope HF_HOME=$TASK/cache/hf JITTOR_HOME=$CACHE TMPDIR=$TASK/tmp/$SLURM_JOB_ID MAX_JOBS=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89 JITTOR_TORCH_SHIM=1
CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
export CUDA_HOME nvcc_path="$CUDA_HOME/bin/nvcc" JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
source "$VENV/bin/activate"
export PYTHONPATH="$TASK/scripts${PYTHONPATH:+:$PYTHONPATH}"
export CUDA21_LOCAL_MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
export CUDA21_LOCAL_DATA=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261015-qwen2-causal-sft-bf16-postmerge-v2/train.jsonl
export CUDA21_TEST_OUTPUT_DIR="$RUN/sft-output"
cd "$DOWNSTREAM"
test "$(git rev-parse HEAD)" = 95a595397692edd9eae5794c869aa6be088f4f15
test "$(git -C "$CORE" rev-parse HEAD)" = 507742d6c03fcad9a8609d078811dc5c4f7eea00
test -f "$CUDA21_LOCAL_MODEL/model.safetensors"
test -f "$CUDA21_LOCAL_DATA"
python - <<'PY'
import json
from importlib.metadata import version
from pathlib import Path
d=json.loads(Path('compatibility.json').read_text())
assert d['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2', d['upstream_commit']
assert version('evalscope')=='1.14.1'
print('downstream=95a595397692edd9eae5794c869aa6be088f4f15')
print('core=507742d6c03fcad9a8609d078811dc5c4f7eea00')
print('swift_snapshot='+d['upstream_commit'])
print('evalscope='+version('evalscope'))
PY
sha256sum upstream/snapshot/tests/train/test_train_eval.py "$TASK/scripts/test_train_eval_asset_adapter.py"
nvcc --version
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
python -m pytest -q upstream/snapshot/tests/train/test_train_eval.py::test_train_eval_loop --tb=short -p test_train_eval_asset_adapter
