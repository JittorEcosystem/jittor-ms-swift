#!/usr/bin/env bash
#SBATCH --job-name=msw-c32-preflight
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-32/logs/preflight-%j.log
set -euo pipefail

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-32"
python="$state/env/bin/python"
source="$state/source"
downstream="$source/downstream"
site="$state/env/lib/python3.11/site-packages"
run="$state/output/preflight-$SLURM_JOB_ID"
downstream_sha=$(git -C "$downstream" rev-parse HEAD)

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0
export JT_CUDA_KERNEL_MATH=strict JT_BUILD_CACHE_NAME=cuda32-loraga JITTOR_TORCH_SKIP_EXT_BUILD=1
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export XDG_CACHE_HOME="$state/cache/xdg" HF_HOME="$state/cache/hf"
export TMPDIR="$state/tmp/preflight-$SLURM_JOB_ID"
export CUDA32_AUDIT="$run/loraga-audit.json"
mkdir -p "$run" "$TMPDIR" "$site" "$state/cache"
candidate_site="$base/envs/formal-candidate/lib/python3.11/site-packages"
test -d "$candidate_site"
printf '%s\n' "$candidate_site" > "$site/00-cuda32-formal-candidate.pth"
cd "$TMPDIR"

nvidia-smi --query-gpu=name,uuid,driver_version --format=csv | tee "$run/gpu.csv"
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
case "$gpu_name" in
  *4090*) gpu_arch=89 ;;
  *A100*) gpu_arch=80 ;;
  *H100*) gpu_arch=90 ;;
  *) echo "No approved CUDA architecture mapping for GPU: $gpu_name" >&2; exit 2 ;;
esac
export JT_BUILD_CUDA_ARCHS="$gpu_arch"
export JITTOR_HOME="$state/cache/jittor-507742d-cp311-cuda12.2-sm$gpu_arch"
export JITTOR_TORCH_CACHE_ROOT="$state/cache/torch-shim-507742d-sm$gpu_arch"
build_key="core=507742d6c03fcad9a8609d078811dc5c4f7eea00;compat=507742d6c03fcad9a8609d078811dc5c4f7eea00;downstream=$downstream_sha;python=3.11.15;nvcc=12.2.140;compiler=g++11.5.0;torch=2.11.0+cpu;shim=2.0.2;gpu=$gpu_name;sm=$gpu_arch;JT_USE_CUDA=1;JT_USE_PARALLEL_OP_COMPILER=0;JT_CUDA_KERNEL_MATH=strict;JT_BUILD_CACHE_NAME=cuda32-loraga;JITTOR_TORCH_SKIP_EXT_BUILD=1;JITTOR_ECOSYSTEM_TF32=0"
printf 'export JT_BUILD_CUDA_ARCHS=%q\nexport JITTOR_HOME=%q\nexport JITTOR_TORCH_CACHE_ROOT=%q\nexport JT_CUDA_KERNEL_MATH=%q\nexport JT_BUILD_CACHE_NAME=%q\nexport JITTOR_TORCH_SKIP_EXT_BUILD=%q\nexport JT_USE_CUDA=%q\nexport JT_USE_PARALLEL_OP_COMPILER=%q\n' \
  "$JT_BUILD_CUDA_ARCHS" "$JITTOR_HOME" "$JITTOR_TORCH_CACHE_ROOT" "$JT_CUDA_KERNEL_MATH" \
  "$JT_BUILD_CACHE_NAME" "$JITTOR_TORCH_SKIP_EXT_BUILD" "$JT_USE_CUDA" "$JT_USE_PARALLEL_OP_COMPILER" > "$state/cache/build-env.sh"
printf '%s\n' "$build_key" | tee "$run/build-key.txt" "$state/cache/build-key.txt"
"$nvcc_path" --version | tee "$run/nvcc-version.txt"
"$python" -m pip install --no-deps --no-build-isolation --ignore-installed \
  "git+file://$source/jittor@507742d6c03fcad9a8609d078811dc5c4f7eea00"
"$python" -m pip install --no-deps --no-build-isolation --ignore-installed \
  "git+file://$source/jittor@507742d6c03fcad9a8609d078811dc5c4f7eea00#subdirectory=compat"
"$python" -m pip install --no-deps --no-build-isolation --ignore-installed \
  "git+file://$source/LoRA-GA@ac3de62cdb258bbefe4ce8466a278164f21672e0"
"$python" -m pip install --no-deps --no-build-isolation --ignore-installed \
  "git+file://$downstream@$downstream_sha"

"$python" -u - <<'PY' | tee "$run/runtime.log"
import importlib.metadata as md
import json
from pathlib import Path
for name in ("jittor", "jittor-compat", "ms-swift", "peft", "lora_ga", "transformers", "torch"):
    d = md.distribution(name)
    direct = Path(d._path) / "direct_url.json"
    print("DIST", name, d.version, direct.read_text() if direct.exists() else "no-direct-url")
swift_direct = md.distribution("ms-swift").read_text("direct_url.json")
assert "ff5128777dd3dc5538f1a95fbcc29442c327d7d2" in swift_direct
assert md.distribution("lora_ga").version == "0.1"
import jittor as jt
import torch
assert jt.flags.use_cuda == 1, f"Jittor CUDA flag is {jt.flags.use_cuda}"
assert torch.cuda.is_available(), "Torch-compatible CUDA facade is unavailable"
x = torch.tensor([2.0, 3.0], device="cuda")
value = float((x * x).sum().item())
assert value == 13.0, value
print("CUDA_TENSOR", value, "torch", torch.__file__, "jittor", jt.__file__)
print("FALLBACK_COUNT", jt.core.backend_fallback_count())
import lora_ga
import dataclasses
from swift.arguments import SftArguments, get_supported_tuners
fields = {field.name for field in dataclasses.fields(SftArguments)}
required = {"init_weights", "lora_ga_batch_size", "lora_ga_iters",
            "lora_ga_max_length", "lora_ga_direction", "lora_ga_scale"}
assert required <= fields, f"Swift SFT fields missing: {sorted(required - fields)}"
assert "lora" in get_supported_tuners()
print("LORAGA_IMPORT", lora_ga.__file__)
print("SWIFT_PINNED", md.distribution("ms-swift").version)
PY

sha256sum /home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B/config.json \
  /home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B/model.safetensors \
  /home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl \
  | tee "$run/assets.sha256"
"$python" - "$run/receipt.json" "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$gpu_name" "$gpu_arch" "$JITTOR_HOME" <<'PY'
import json, sys
from pathlib import Path
json.dump({"task_id":"CUDA-32","job_id":sys.argv[2],"node":sys.argv[3],
           "phase":"environment_collection_and_cuda_warmup",
           "exit_code":0,"gpu_name":sys.argv[4],"cuda_arch":sys.argv[5],"jittor_home":sys.argv[6],
           "core_commit":"507742d6c03fcad9a8609d078811dc5c4f7eea00",
           "loraga_commit":"ac3de62cdb258bbefe4ce8466a278164f21672e0",
           "swift_commit":"ff5128777dd3dc5538f1a95fbcc29442c327d7d2",
           "artifacts":str(Path(sys.argv[1]).parent)},
          open(sys.argv[1],"w"),indent=2)
PY
