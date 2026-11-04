#!/usr/bin/env bash
#SBATCH --job-name=msw-c33-preflight
#SBATCH --partition=s1
#SBATCH --nodelist=cscg-qh04
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-33/logs/preflight-%j.log
set -euo pipefail

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-33"
source="$base/source-audit/CUDA-33/downstream"
python="$base/envs/formal-candidate/bin/python"
site="$state/envs/cuda33-site"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
run="$state/output/preflight-$SLURM_JOB_ID"

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export JITTOR_HOME="$state/cache/fa124-f829-cp311-cuda12.2-sm89"
export JITTOR_TORCH_CACHE_ROOT="$state/cache/torch-shim"
export XDG_CACHE_HOME="$state/cache/xdg" HF_HOME="$state/cache/hf"
export TMPDIR="$state/tmp/preflight-$SLURM_JOB_ID"
export JT_BUILD_CACHE_NAME=cuda-33-llamapro
export PYTHONPATH="$site"
mkdir -p "$run" "$TMPDIR" "$site"
cd "$TMPDIR"

"$python" -m pip install --no-deps --no-build-isolation --target "$site" "$source"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv | tee "$run/gpu.csv"
sha256sum "$model/config.json" "$model/model.safetensors" "$model/tokenizer.json" \
  /home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl \
  | tee "$run/assets.sha256"

"$python" -u - <<'PY' | tee "$run/runtime.log"
import importlib.metadata as md
import json
from pathlib import Path
for name in ("jittor-ms-swift", "jittor", "jittor-compat", "ms-swift", "transformers", "trl"):
    dist = md.distribution(name)
    direct = Path(dist._path) / "direct_url.json"
    print("DIST", name, dist.version, direct.read_text() if direct.exists() else "no-direct-url")
import jittor as jt
import torch
assert jt.flags.use_cuda == 1, f"Jittor CUDA flag is {jt.flags.use_cuda}"
assert torch.cuda.is_available(), "Torch-compatible CUDA facade is unavailable"
x = torch.tensor([2.0, 3.0], device="cuda")
value = float((x * x).sum().item())
assert value == 13.0, value
print("CUDA_TENSOR", value, "torch", torch.__file__, "jittor", jt.__file__)
print("FALLBACK_COUNT", jt.core.backend_fallback_count())
PY

"$python" -u - "$run/swift-llamapro.json" <<'PY' | tee "$run/swift-llamapro.log"
import dataclasses
import json
import sys
from pathlib import Path
from swift.arguments import SftArguments, get_supported_tuners
from swift.tuners import LLaMAPro, LLaMAProConfig
fields = {f.name for f in dataclasses.fields(SftArguments)}
required = {"tuner_type", "llamapro_num_new_blocks", "llamapro_num_groups", "external_plugins", "callbacks"}
assert required <= fields, f"Swift SFT argument fields missing: {sorted(required - fields)}"
assert "llamapro" in get_supported_tuners()
config = LLaMAProConfig(model_type="qwen2", num_new_blocks=2, num_groups=2)
assert config.num_new_blocks == 2 and config.num_groups == 2
result = {"sft_argument_fields": sorted(required), "supported_tuners_contains_llamapro": True,
          "config_model_type": config.model_type, "new_blocks": config.num_new_blocks,
          "groups": config.num_groups, "implementation": LLaMAPro.__module__}
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
print("SWIFT_PUBLIC_LLAMAPRO", json.dumps(result, sort_keys=True))
PY
python3 - "$run/result.json" "$SLURM_JOB_ID" "$SLURMD_NODENAME" <<'PY'
import json,sys
json.dump({"job_id":sys.argv[2],"node":sys.argv[3],"stage":"environment_collection_and_cuda_warmup","exit_code":0},open(sys.argv[1],"w"),indent=2)
PY
echo CUDA33_PREFLIGHT_PASSED
