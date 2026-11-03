#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_DIR:?Set MODEL_DIR to the existing local Qwen2-0.5B model}"
: "${INPUT_JSONL:?Set INPUT_JSONL to the existing fixed SFT JSONL}"
: "${CUDA19_RUN_DIR:?Set CUDA19_RUN_DIR to a stable task-local output directory}"
: "${CUDA19_EXPECTED_SAMPLE_COUNT:?Set the verified source row count}"
: "${CUDA19_SOURCE_ROOT:?Set the pinned ms-swift source snapshot root}"
 : "${CUDA19_DECLARED_CORE_PIN:?Set the fixed downstream declared core pin}"
 : "${CUDA19_ACTUAL_CORE_COMMIT:?Set the installed core/compat VCS commit verified on the compute node}"
export CUDA19_EXPECTED_SAMPLE_COUNT CUDA19_DECLARED_CORE_PIN CUDA19_ACTUAL_CORE_COMMIT

model_dir=$(realpath "$MODEL_DIR")
input_jsonl=$(realpath "$INPUT_JSONL")
source_root=$(realpath "$CUDA19_SOURCE_ROOT")
run_dir=$(realpath -m "$CUDA19_RUN_DIR")
[[ -d "$model_dir" && -f "$input_jsonl" && -d "$source_root" ]]
mkdir -p "$run_dir"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false
export CUDA19_RUN_DIR="$run_dir"
export CUDA19_CACHE_DIR="${CUDA19_CACHE_DIR:-$run_dir/cache}"
export CUDA19_CACHE_TRAIN="$CUDA19_CACHE_DIR/train"
export CUDA19_DATASET_RECEIPT="$run_dir/cached-dataset-receipt.json"
export CUDA19_TRAIN_RECEIPT="$run_dir/public-sft-receipt.json"
export CUDA19_MAX_STEPS=${CUDA19_MAX_STEPS:-2}
phase=${1:?choose the export or sft phase}
case "$phase" in export|sft) ;; *) echo "unknown phase: $phase" >&2; exit 2 ;; esac

if [[ "$phase" != sft ]]; then
python - "$model_dir" "$input_jsonl" "$source_root" "$run_dir" <<'PY'
import hashlib, json, pathlib, sys
model, source, swift_root, run = map(pathlib.Path, sys.argv[1:])
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
rows = [line for line in source.read_bytes().splitlines() if line.strip()]
if len(rows) != int(__import__('os').environ['CUDA19_EXPECTED_SAMPLE_COUNT']):
    raise SystemExit(f'fixed input row count mismatch: {len(rows)}')
modules = ['swift/pipelines/export/cached_dataset.py', 'swift/pipelines/train/sft.py',
           'swift/pipelines/utils.py']
manifest = {
  'model_dir': str(model), 'input_jsonl': str(source),
  'input_sha256': sha(source), 'input_rows': len(rows),
  'swift_source_root': str(swift_root),
  'swift_source_sha256': {name: sha(swift_root / name) for name in modules},
}
(run / 'input-manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
PY
fi

# Export is upstream CPU/data preparation. Keep the Jittor shim out of this
# phase; the actual public SFT below runs with the pinned Jittor environment.
if [[ "$phase" != sft ]]; then
  # Cached-dataset export only needs a tokenizer and CPU dataset transforms.
  # Run it with real Torch and without Jittor CUDA/shim activation.
  unset JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT JITTOR_TORCH_PROJECT_ROOT
  unset JT_USE_CUDA JITTOR_HOME XDG_CACHE_HOME
  export JITTOR_TORCH_SKIP_EXT_BUILD=1
  swift export \
  --model "$model_dir" \
  --dataset "$input_jsonl" \
  --to_cached_dataset true \
  --attn_impl sdpa \
  --output_dir "$CUDA19_CACHE_DIR" \
  --torch_dtype float32 \
  --dataset_num_proc 1 2>&1 | tee "$run_dir/export.log"

python - "$CUDA19_CACHE_TRAIN" "$CUDA19_EXPECTED_SAMPLE_COUNT" <<'PY'
import sys, json, os
from datasets import load_from_disk
dataset = load_from_disk(sys.argv[1])
expected = int(sys.argv[2])
if len(dataset) != expected:
    raise SystemExit(f'exported cache row count {len(dataset)} != {expected}')
if not {'messages', 'dataset', 'lengths'}.issubset(dataset.column_names):
    raise SystemExit(f'public cache columns do not contain messages/dataset/lengths: {dataset.column_names}')
lengths = [int(n[0] if isinstance(n, (list, tuple)) else n) for n in dataset['lengths']]
if any(n <= 0 for n in lengths):
    raise SystemExit('public cache contains an empty sample length')
print(f'exported cache: rows={len(dataset)} columns={dataset.column_names}')
with open(os.environ['CUDA19_DATASET_RECEIPT'], 'w') as stream:
    json.dump({'exported': True, 'sample_count': len(dataset), 'raw_columns': dataset.column_names,
               'raw_lengths': lengths}, stream, indent=2)
    stream.write('\n')
PY
fi

if [[ "$phase" == export ]]; then exit 0; fi
[[ -d "$CUDA19_CACHE_TRAIN" ]]

# The public SFT command receives only --cached_dataset; the plugin confirms
# that Swift entered get_cached_dataset and that the trainer updated weights.
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
swift sft \
  --model "$model_dir" \
  --cached_dataset "$CUDA19_CACHE_TRAIN" \
  --attn_impl sdpa \
  --torch_dtype float32 \
  --fp16 false \
  --bf16 false \
  --gradient_checkpointing false \
  --optim adamw_torch \
  --tuner_type lora \
  --target_modules q_proj k_proj v_proj o_proj \
  --lora_rank 4 \
  --learning_rate 1e-4 \
  --max_steps "$CUDA19_MAX_STEPS" \
  --logging_steps 1 \
  --save_strategy no \
  --report_to none \
  --output_dir "$run_dir/sft" \
  --external_plugins "$(dirname "$0")/audit_plugin.py" \
  --callbacks cuda19_cache_audit 2>&1 | tee "$run_dir/sft.log"

python "$(dirname "$0")/validate_receipts.py" | tee "$run_dir/validation-summary.json"
