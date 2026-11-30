#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 fixture|epoch|resume SWIFT_SOURCE MODEL_DIR SELF_COGNITION_JSONL OUTPUT_DIR" >&2
    exit 2
}

(( $# == 5 )) || usage
mode="$1"
[[ $mode == fixture || $mode == epoch || $mode == resume ]] || usage
swift_source=$(cd "$2" && pwd)
export REFT_MODEL_DIR
REFT_MODEL_DIR=$(cd "$3" && pwd)
export T04_REFT_DATA_PATH
T04_REFT_DATA_PATH=$(cd "$(dirname "$4")" && pwd)/$(basename "$4")
mkdir -p "$5"
output=$(cd "$5" && pwd)
task=$(cd "$(dirname "$0")" && pwd)
evidence=$(cd "$task/../../docs/cuda-evidence" && pwd)
upstream="$swift_source/examples/train/tuners/reft/train.sh"

[[ $(git -C "$swift_source" rev-parse HEAD) == ff5128777dd3dc5538f1a95fbcc29442c327d7d2 ]]
git -C "$swift_source" diff --quiet HEAD -- examples/train/tuners/reft
test -s "$T04_REFT_DATA_PATH"
: "${REFT_NATIVE_PYTHON:?Set the absolute path to the native Python executable}"
: "${REFT_NATIVE_PYTHONPATH:?Set the native pyreft/pyvene dependency path}"
export T04_REFT_NATIVE_ROTATION_FIXTURE="${T04_REFT_NATIVE_ROTATION_FIXTURE:-$output/rotation-fixture}"
export REFT_GPU_MASK="${CUDA_VISIBLE_DEVICES:?Select a single allocated NVIDIA GPU}"
[[ $REFT_GPU_MASK != *,* ]] || usage
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
export REFT_DATASET_AUDIT="$evidence/reft-201194/dataset_audit.py"
export REFT_ROTATION_AUDIT="$evidence/reft-201194/shared_rotation_audit.py"
export REFT_PINNED_ROOT="$evidence/reft-201194"

run_native() {
    env JITTOR_TORCH_SHIM=0 REFT_RUN_PYTHON="$REFT_NATIVE_PYTHON" \
        PYTHONPATH="$swift_source:$REFT_NATIVE_PYTHONPATH" "$@"
}

if [[ $mode == fixture ]]; then
    export REFT_ROTATION_AUDIT="$task/capture_rotation.py" REFT_PROBE_ONLY=1
    export PATH="$REFT_PINNED_ROOT/bin:$PATH" REFT_OUTPUT="$output/native-fixture"
    run_native bash "$upstream" > "$REFT_OUTPUT.log" 2>&1
    exit
fi
test -s "$T04_REFT_NATIVE_ROTATION_FIXTURE/index.json"
: "${REFT_JITTOR_PYTHON:?Set the absolute path to the patched Jittor Python executable}"
: "${REFT_JITTOR_PYTHONPATH:?Set the patched Jittor and auxiliary dependency paths}"
export JT_BACKEND=cuda backend_fallback=error

run_jittor() {
    env JITTOR_TORCH_SHIM=1 REFT_RUN_PYTHON="$REFT_JITTOR_PYTHON" \
        PYTHONPATH="$REFT_JITTOR_PYTHONPATH:$swift_source" "$@"
}

if [[ $mode == epoch ]]; then
    export PATH="$REFT_PINNED_ROOT/bin:$PATH"
    REFT_OUTPUT="$output/native-epoch" run_native bash "$upstream" > "$output/native-epoch.log" 2>&1
    REFT_OUTPUT="$output/jittor-epoch" run_jittor bash "$upstream" > "$output/jittor-epoch.log" 2>&1
    SLURM_JOB_ID=${SLURM_JOB_ID:-manual} SLURM_STEP_ID=${SLURM_STEP_ID:-local} run_native \
        "$REFT_NATIVE_PYTHON" "$evidence/reft-qwen25-eager-200571/record_native.py" \
        "$output/native-epoch" "$output/native-reference.json"
    run_native "$REFT_NATIVE_PYTHON" "$evidence/reft-qwen25-eager-200571/compare_epoch.py" \
        "$output/native-reference.json" "$output/jittor-epoch" > "$output/epoch-comparison.json"
    checkpoints=("$output/jittor-epoch"/*/checkpoint-63)
    (( ${#checkpoints[@]} == 1 ))
    test -s "${checkpoints[0]}/trainer_state.json"
    printf 'Who are you?\nexit\n' | run_jittor "$REFT_JITTOR_PYTHON" -u -m swift.cli.main infer \
        --model "$REFT_MODEL_DIR" --model_type qwen2 --template qwen2_5 --attn_impl eager \
        --tuner_type reft --adapters "${checkpoints[0]}" --load_args false --max_new_tokens 32 \
        > "$output/jittor-epoch-reload.log" 2>&1
    grep -E '^<<< [^[:space:]]' "$output/jittor-epoch-reload.log"
    exit
fi

export PATH="$task/bin:$PATH"
export REFT_ROTATION_AUDIT="$task/resume_rotation_audit.py"
export REFT_DATASET_AUDIT="$task/resume_dataset_audit.py"
run_id="${SLURM_JOB_ID:-manual}"
for backend in native jittor; do
    full="$output/$backend-full-$run_id"
    resumed="$output/$backend-resumed-$run_id"
    if [[ $backend == jittor ]]; then export JT_ASYNC_EXECUTION=0; fi
    REFT_OUTPUT="$full" "run_$backend" bash "$upstream" > "$full.log" 2>&1
    checkpoints=("$full"/*/checkpoint-1)
    (( ${#checkpoints[@]} == 1 ))
    for file in optimizer.pt scheduler.pt rng_state.pth trainer_state.json; do
        test -s "${checkpoints[0]}/$file"
    done
    REFT_OUTPUT="$resumed" REFT_RESUME_FROM="${checkpoints[0]}" \
        "run_$backend" bash "$upstream" > "$resumed.log" 2>&1
    grep -F 'REFT_OPTIMIZER_SCHEDULER_RESTORED_EXACT 84' "$resumed.log"
    cmp "$full.microbatches.boundary.json" "$resumed.microbatches.boundary.json"
    if [[ $backend == native ]]; then
        run_native "$REFT_NATIVE_PYTHON" "$task/compare_training_state.py" "$full" "$resumed" \
            > "$output/native-training-state.json"
    fi
done
run_native "$REFT_NATIVE_PYTHON" "$task/compare_resume.py" \
    "$output/native-full-$run_id.microbatches.jsonl" "$output/native-resumed-$run_id.microbatches.jsonl" \
    "$output/jittor-full-$run_id.microbatches.jsonl" "$output/jittor-resumed-$run_id.microbatches.jsonl" \
    > "$output/resume-comparison.json"
