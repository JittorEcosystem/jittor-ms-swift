#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
node='tests/test_adapter_tuner_cuda_integration.py::test_qwen2_adapter_activation_and_saved_state_reuse'
for name in ADAPTER_CANDIDATE ADAPTER_MODEL ADAPTER_OLD_ARRAYS ADAPTER_OUTPUT_ROOT ADAPTER_CACHE_ROOT ADAPTER_NVCC_PATH ADAPTER_PYTHON_CONFIG_PATH ADAPTER_EXPECTED_JIT_KEY; do
  test -n "${!name:-}" || { echo "missing $name" >&2; exit 2; }
done
test -n "${SLURM_JOB_ID:-}" && test -n "${SLURM_STEP_ID:-}" && test "${SLURM_STEP_ID}" != batch
test -n "${SLURMD_NODENAME:-}" && test -n "${CUDA_VISIBLE_DEVICES:-}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
test -x "$ADAPTER_CANDIDATE"
test -x "$ADAPTER_NVCC_PATH"
test -x "$ADAPTER_PYTHON_CONFIG_PATH"
test -f "$ADAPTER_MODEL/model.safetensors"
test -f "$ADAPTER_OLD_ARRAYS"
test ! -e "$ADAPTER_OUTPUT_ROOT" && test ! -e "$ADAPTER_CACHE_ROOT"
"$ADAPTER_CANDIDATE" -S "$root/tools/task_adapter_tuner/portable_gate.py" --check
mkdir -p "$(dirname -- "$ADAPTER_OUTPUT_ROOT")" "$(dirname -- "$ADAPTER_CACHE_ROOT")"
exec 9>"$ADAPTER_CACHE_ROOT.owner.lock"
flock -n 9 || { echo "same full JITTOR_HOME writer" >&2; exit 88; }
mkdir "$ADAPTER_OUTPUT_ROOT" "$ADAPTER_CACHE_ROOT"
mkdir "$ADAPTER_OUTPUT_ROOT/cases" "$ADAPTER_CACHE_ROOT/torch" "$ADAPTER_CACHE_ROOT/xdg" "$ADAPTER_CACHE_ROOT/tmp"
export JITTOR_HOME="$ADAPTER_CACHE_ROOT/jittor" JITTOR_TORCH_CACHE_ROOT="$ADAPTER_CACHE_ROOT/torch"
export XDG_CACHE_HOME="$ADAPTER_CACHE_ROOT/xdg" TMPDIR="$ADAPTER_CACHE_ROOT/tmp"
export JT_BUILD_CUDA_ARCHS=89 JT_CUDA_KERNEL_MATH=strict
export JT_BUILD_CACHE_NAME=adapter-module-mro-67-deterministic
export JITTOR_TORCH_SKIP_EXT_BUILD=1 JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 MAX_JOBS=4
export JITTOR_ECOSYSTEM_TF32=0 USE_UNIQUE_THREAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_MAX_THREADS=4
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export nvcc_path="$ADAPTER_NVCC_PATH" JT_BUILD_PYTHON_CONFIG_PATH="$ADAPTER_PYTHON_CONFIG_PATH"
unset PYTHONPATH JITTOR_TORCH_SHIM JITTOR_TORCH_INDEPENDENT
started="$(date +%s)"
set +e
timeout --signal=TERM --kill-after=20s 480 "$ADAPTER_CANDIDATE" -c 'import jittor' > "$ADAPTER_OUTPUT_ROOT/bootstrap.stdout" 2> "$ADAPTER_OUTPUT_ROOT/bootstrap.stderr"
bootstrap_rc=$?
set -e
printf '%s\n' "$bootstrap_rc" > "$ADAPTER_OUTPUT_ROOT/bootstrap.exit"
if [ "$bootstrap_rc" -eq 3 ]; then
  grep -Fq 'jit_utils was rebuilt and cannot be reloaded in this process' "$ADAPTER_OUTPUT_ROOT/bootstrap.stderr"
  test "$(find "$JITTOR_HOME" -type f -name 'jit_utils_core*.so' | wc -l)" -eq 1
  test "$(find "$JITTOR_HOME" -type f -name 'jit_utils_core*.so.key' | wc -l)" -eq 1
  timeout --signal=TERM --kill-after=20s 180 "$ADAPTER_CANDIDATE" -c 'import jittor' > "$ADAPTER_OUTPUT_ROOT/bootstrap-second.stdout" 2> "$ADAPTER_OUTPUT_ROOT/bootstrap-second.stderr"
elif [ "$bootstrap_rc" -ne 0 ]; then
  exit "$bootstrap_rc"
fi
case "$ADAPTER_EXPECTED_JIT_KEY" in
  .cache/jittor/*) ;;
  *) echo 'invalid relative JIT key' >&2; exit 88 ;;
esac
test -d "$JITTOR_HOME/$ADAPTER_EXPECTED_JIT_KEY"
test "$(find "$JITTOR_HOME" -type f -name 'jittor_core*.so' | wc -l)" -eq 1
test "$(find "$JITTOR_HOME/$ADAPTER_EXPECTED_JIT_KEY" -maxdepth 1 -type f -name 'jittor_core*.so' | wc -l)" -eq 1
cd "$root"
strict_rc=0
for i in {1..8}; do
  index="$(printf '%02d' "$i")"
  export ADAPTER_RUN="$ADAPTER_OUTPUT_ROOT/cases/strict-$index"
  mkdir "$ADAPTER_RUN"
  remaining=$(( started + 1400 - $(date +%s) ))
  if [ "$remaining" -le 0 ]; then strict_rc=124; break; fi
  set +e
  timeout --signal=TERM --kill-after=20s "$remaining" "$ADAPTER_CANDIDATE" -m pytest -q -s "$node" --junitxml="$ADAPTER_OUTPUT_ROOT/junit-$index.xml" > "$ADAPTER_OUTPUT_ROOT/pytest-$index.log" 2>&1
  strict_rc=$?
  set -e
  printf '%s\n' "$strict_rc" > "$ADAPTER_OUTPUT_ROOT/pytest-$index.exit"
  if [ "$strict_rc" -ne 0 ]; then break; fi
  set +e
  "$ADAPTER_CANDIDATE" -S "$root/tools/task_adapter_tuner/portable_gate.py" \
    --junit "$ADAPTER_OUTPUT_ROOT/junit-$index.xml" \
    --save "$ADAPTER_RUN/activation/save/runtime.json" \
    --reload "$ADAPTER_RUN/activation/reload/runtime.json" \
    > "$ADAPTER_OUTPUT_ROOT/strict-$index.json" 2> "$ADAPTER_OUTPUT_ROOT/strict-$index.stderr"
  gate_rc=$?
  set -e
  if [ "$gate_rc" -ne 0 ]; then strict_rc=88; break; fi
done
key_count="$(find "$JITTOR_HOME" -type f -name '*.so.key' | wc -l)"
if [ "$key_count" -gt 128 ]; then strict_rc=88; fi
printf 'hold_begin=%s\n' "$(date --iso-8601=seconds)" > "$ADAPTER_OUTPUT_ROOT/evidence-hold.txt"
sleep 300
printf 'hold_end=%s\n' "$(date --iso-8601=seconds)" >> "$ADAPTER_OUTPUT_ROOT/evidence-hold.txt"
find "$ADAPTER_OUTPUT_ROOT" -type f ! -name raw.sha256 -print0 | sort -z | xargs -0 -r sha256sum > "$ADAPTER_OUTPUT_ROOT/raw.sha256"
exit "$strict_rc"
