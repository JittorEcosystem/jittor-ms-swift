#!/bin/bash
# Bounded CUDA-23 run for the public ms-swift new-special-tokens example.
# Submit only after the task's GPU lease and first-JIT lock are granted.
#SBATCH --job-name=msw-c23-tokens
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1

set -euo pipefail
: "${SLURM_JOB_ID:?Must run inside a Slurm allocation}"
: "${SLURMD_NODENAME:?Must run on a Slurm compute node}"

base=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
state="$base/tasks/CUDA-23"
source="$base/source-audit/CUDA-23/downstream"
core_source="$state/vcs/jittor-0a23"
candidate_python="$state/venv/bin/python"
framework_site="$state/venv/lib/python3.11/site-packages"
model=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
model_receipt="$base/source-audit/CUDA-23/model-receipt.json"
inputs="$state/inputs"
run="$state/output/$SLURM_JOB_ID"
scripts="$source/tools/training"

test -x "$base/envs/formal-candidate/bin/python"
test "$(git -C "$core_source" rev-parse HEAD)" = 0a23c2410cf3571e15200466b4caf4019f90d8cf
test "$(git -C "$core_source" rev-parse --is-shallow-repository)" = false
test -d "$model"
test -s "$model_receipt"
test -s "$inputs/train.jsonl"
test -s "$inputs/tokens.txt"
test "$(git -C "$source" rev-parse HEAD)" = 08f2f16bd9859d438d79567e0bf51ecc20c76251

unset PYTHONPATH JITTOR_COMPAT_SOURCE JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT
unset NPROC_PER_NODE NNODES NODE_RANK MASTER_ADDR MASTER_PORT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
if [ ! -x "$candidate_python" ]; then
  "$base/envs/formal-candidate/bin/python" -m venv --system-site-packages "$state/venv"
fi
test -x "$candidate_python"
mkdir -p "$framework_site"
base_site=$("$base/envs/formal-candidate/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s\n' "$base_site" > "$framework_site/formal_candidate.pth"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DEACTIVATE_ASYNC_LOAD=1 JITTOR_ECOSYSTEM_TF32=0
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HOME="$state/cache/home" TORCH_HOME="$state/cache/torch"
export JITTOR_HOME="$state/cache/jittor" XDG_CACHE_HOME="$state/cache/xdg"
export HF_HOME="$state/cache/hf" TMPDIR="$state/tmp/$SLURM_JOB_ID"
export JT_BUILD_CACHE_NAME=cuda-23-special-token-08f2f16
export PYTHONPATH="$scripts:$source/tools"

mkdir -p "$run" "$TMPDIR" "$state/logs" "$framework_site"
# The reusable formal-candidate environment carries CUDA-16's fa124 core.
# Keep that shared environment untouched and use a task-local virtual
# environment with the exact core and compat commits required by this protocol.
if ! "$candidate_python" - "$framework_site" <<'PY'
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
site = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(site))
expected = "0a23c2410cf3571e15200466b4caf4019f90d8cf"
try:
    for name in ("jittor", "jittor-compat"):
        dist = metadata.distribution(name)
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        if direct.get("vcs_info", {}).get("commit_id") != expected:
            raise RuntimeError(name + " task environment has wrong VCS identity")
except metadata.PackageNotFoundError:
    raise SystemExit(1)
PY
then
  # Install from the task-private, complete VCS mirror. The local file
  # transport does not support partial-clone filtering, so remove only that
  # optional flag. All Git commands and remaining arguments pass through
  # unchanged, preserving the real pinned VCS receipt.
  git_wrapper="$state/bin"
  mkdir -p "$git_wrapper"
  real_git=$(command -v git)
  cat > "$git_wrapper/git" <<EOF
#!/bin/bash
args=()
for arg in "\$@"; do
  [ "\$arg" = --filter=blob:none ] && continue
  args+=("\$arg")
done
exec "$real_git" "\${args[@]}"
EOF
  chmod 0755 "$git_wrapper/git"
  PATH="$git_wrapper:$PATH" "$base/envs/formal-candidate/bin/python" -m pip install --disable-pip-version-check --no-index --no-build-isolation --no-deps --prefix "$state/venv" --ignore-installed \
    "jittor @ git+file://$core_source@0a23c2410cf3571e15200466b4caf4019f90d8cf" \
    "jittor-compat @ git+file://$core_source@0a23c2410cf3571e15200466b4caf4019f90d8cf#subdirectory=compat"
fi
export PYTHONPATH="$framework_site:$scripts:$source/tools"
export JITTOR_ECOSYSTEM_PACKAGE_SITE="$framework_site"
cd "$TMPDIR"

echo "CUDA23_START job=$SLURM_JOB_ID node=$SLURMD_NODENAME"
date -u
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
"$candidate_python" - "$model" "$model_receipt" <<'PY'
import json
from pathlib import Path
import sys
model = Path(sys.argv[1])
receipt = json.loads(Path(sys.argv[2]).read_text())
weights = receipt["weights"]["model.safetensors"]
if model.stat().st_mtime_ns <= 0 or (model / "model.safetensors").stat().st_size != weights["bytes"]:
    raise SystemExit("Existing model cache differs from the previously verified fixed receipt")
print("REUSED_MODEL_RECEIPT", json.dumps(receipt, sort_keys=True))
PY
sha256sum "$model/config.json" "$model/tokenizer.json" \
  "$inputs/train.jsonl" "$inputs/tokens.txt" \
  "$scripts/run_swift_cli_cuda.py" "$scripts/audit_new_special_tokens.py"

"$candidate_python" -u "$scripts/run_swift_cli_cuda.py" sft \
  --runtime-report "$run/runtime-sft.json" \
  --model "$model" --tuner_type lora --dataset "$inputs/train.jsonl" \
  --new_special_tokens "$inputs/tokens.txt" --torch_dtype float32 --fp16 false \
  --num_train_epochs 1 --max_steps 2 --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 --learning_rate 1e-4 --lora_rank 8 \
  --lora_alpha 16 --target_modules all-linear --modules_to_save embed_tokens lm_head \
  --gradient_accumulation_steps 1 --gradient_checkpointing false \
  --save_strategy steps --save_steps 1 --save_total_limit 2 --logging_steps 1 \
  --max_length 128 --attn_impl eager --report_to none --output_dir "$run/train"

checkpoint1=$(find "$run/train" -type d -name checkpoint-1 -print -quit)
checkpoint2=$(find "$run/train" -type d -name checkpoint-2 -print -quit)
test -n "$checkpoint1" && test -n "$checkpoint2"
"$candidate_python" -u "$scripts/audit_new_special_tokens.py" audit \
  --model "$model" --dataset "$inputs/train.jsonl" --token-file "$inputs/tokens.txt" \
  --checkpoint1 "$checkpoint1" --checkpoint2 "$checkpoint2" --output "$run/embedding-audit.json"

# Load the saved adapter in a fresh interpreter, then check the actual CUDA
# logits and a short generation. This intentionally does not merge LoRA.
"$candidate_python" -u "$scripts/run_swift_cli_cuda.py" reload-forward \
  --runtime-report "$run/runtime-reload.json" \
  --model "$model" --adapter "$checkpoint2" --token-file "$inputs/tokens.txt" \
  --output "$run/reload-audit.json"

echo CUDA23_PUBLIC_NEW_SPECIAL_TOKENS_PASSED
