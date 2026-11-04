#!/usr/bin/env bash
#SBATCH --job-name=msw-cuda26-t01-sft
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-26/logs/run-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-26/logs/run-%j.err
set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-26"
SRC="$STATE/source-audit/CUDA-26/downstream"
BASE="$STATE/envs/formal-candidate"
OVERLAY="$TASK/envs/formal-candidate-f829"
SITE="$OVERLAY/lib/python3.11/site-packages"
PYTHON="$BASE/bin/python"
MODEL_DIR=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0___5B
INPUT_JSONL=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v5/train.jsonl
RUN="$TASK/runs/base-chat-generate-$SLURM_JOB_ID"
CACHE="$TASK/cache/jittor-f829-cp311-cu122-sm89"
CORE=f82913e38fbf0487e64a898449a75e1021e520c4

mkdir -p "$TASK/logs" "$TASK/home" "$TASK/tmp" "$RUN" "$CACHE/xdg"
export HOME="$TASK/home" TMPDIR="$TASK/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export PATH="$OVERLAY/lib/bin:$BASE/bin:$PATH"
export PYTHONPATH="$SITE:$BASE/lib/python3.11/site-packages:$SRC/tools/training:$SRC/tools/task_base_to_chat"
export JITTOR_ECOSYSTEM_PACKAGE_SITE="$SITE"
export JITTOR_HOME="$CACHE/jittor" XDG_CACHE_HOME="$CACHE/xdg"
export JITTOR_TORCH_CACHE_ROOT="$CACHE/shim"
export JITTOR_TORCH_RUNTIME_ROOT="$CACHE/runtime"
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89
export JT_BUILD_CACHE_NAME=cuda26-f829-qwen2-base-sft
export JITTOR_ECOSYSTEM_TF32=0 JITTOR_TORCH_SHIM=1
export JITTOR_TORCH_SKIP_EXT_BUILD=1
export FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE
export nvcc_path=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DEACTIVATE_ASYNC_LOAD=1 WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false
export CUDA26_OBSERVER=1 CUDA26_RUN_DIR="$RUN"
export CUDA26_LABELS_RECEIPT="$RUN/actual-labels.jsonl"
export CUDA26_GENERATION_RECEIPT="$RUN/raw-generation-token-ids.jsonl"
export CUDA26_TRAIN_RECEIPT="$RUN/trainer-update.json"

test -d "$MODEL_DIR" && test -f "$INPUT_JSONL"
test "$(sha256sum "$INPUT_JSONL" | cut -d' ' -f1)" = f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af
"$PYTHON" "$SRC/tools/task_base_to_chat/prepare_split.py" "$INPUT_JSONL" "$TASK/input"
"$PYTHON" - "$MODEL_DIR" "$INPUT_JSONL" "$TASK/input/split-manifest.json" "$RUN/asset-manifest.json" "$SRC" <<'PY'
import hashlib, json, pathlib, sys
model, source, split, out = map(pathlib.Path, sys.argv[1:5])
source_repo = pathlib.Path(sys.argv[5])
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
config = json.loads((model / 'config.json').read_text())
if config.get('model_type') != 'qwen2' or config.get('architectures') != ['Qwen2ForCausalLM']:
    raise SystemExit(f'unexpected Base model architecture: {config}')
assets = {}
for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'):
    path = model / name
    if not path.is_file():
        raise SystemExit(f'missing local model asset: {path}')
    assets[name] = {'sha256': sha(path), 'size_bytes': path.stat().st_size}
out.write_text(json.dumps({
    'model_path': str(model.resolve()), 'model_type': config['model_type'],
    'architectures': config['architectures'], 'local_only': True, 'assets': assets,
    'source_jsonl': str(source.resolve()), 'source_jsonl_sha256': sha(source),
    'split_manifest_sha256': sha(split),
    'downstream_commit': __import__('subprocess').check_output(
        ['git', '-C', str(source_repo), 'rev-parse', 'HEAD'],
        text=True).strip(),
}, indent=2, sort_keys=True) + '\n')
PY

"$PYTHON" "$SRC/tools/training/run_swift_cli_cuda.py" sft \
  --runtime-report "$RUN/runtime-report.json" \
  --model "$MODEL_DIR" \
  --dataset "$TASK/input/train.jsonl" \
  --val_dataset "$TASK/input/eval.jsonl" \
  --template qwen \
  --attn_impl sdpa \
  --torch_dtype float32 --fp16 false --bf16 false \
  --gradient_checkpointing false \
  --tuner_type lora --target_modules all-linear --lora_rank 8 --lora_alpha 32 \
  --learning_rate 1e-4 --optim adamw_torch \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --max_steps 1 --logging_steps 1 \
  --eval_strategy steps --eval_steps 1 \
  --predict_with_generate true --max_new_tokens 8 \
  --save_strategy steps --save_steps 1 --save_total_limit 1 \
  --report_to none --dataset_num_proc 1 \
  --external_plugins "$SRC/tools/task_base_to_chat/cuda26_audit.py" \
  --callbacks cuda26_audit \
  --output_dir "$RUN/output" 2>&1 | tee "$RUN/public-swift-sft.log"

"$PYTHON" "$SRC/tools/task_base_to_chat/validate_run.py" \
  --run-dir "$RUN" --input-manifest "$TASK/input/split-manifest.json" \
  --runtime-report "$RUN/runtime-report.json" \
  | tee "$RUN/validation-summary.json"
echo "CUDA26_RUN_PASSED job=$SLURM_JOB_ID run=$RUN core=$CORE"
