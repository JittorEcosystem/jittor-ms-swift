#!/usr/bin/env bash
set -Eeuo pipefail
TASK="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
: "${SLURM_JOB_ID:?pool child required}" "${SLURM_STEP_ID:?pool child required}"
: "${SWIFT_DATASET_STATE_ROOT:?}" "${SWIFT_DATASET_SWIFT_SOURCE:?}"
: "${SWIFT_DATASET_PYTHON:?}" "${SWIFT_DATASET_SWIFT_BIN:?}"
: "${SWIFT_DATASET_MODEL:?}" "${SWIFT_DATASET_CACHE_ROOT:?}"
: "${SWIFT_DATASET_CACHE_NAME:?}" "${SWIFT_DATASET_ROOT_WRITER_LOCK:?}"
: "${SWIFT_DATASET_OUTPUT_ROOT:?}" "${SWIFT_DATASET_NVCC:?}"
: "${SWIFT_DATASET_EXPECTED_CORE_SHA256:?}" "${SWIFT_DATASET_LOCK_INODE:?}"
: "${SWIFT_DATASET_LOCK_UID:?}" "${SWIFT_DATASET_LOCK_GID:?}"
: "${SWIFT_DATASET_LOCK_MODE:?}"
[[ -x "$SWIFT_DATASET_PYTHON" && -x "$SWIFT_DATASET_SWIFT_BIN" && -x "$SWIFT_DATASET_NVCC" ]] || exit 86
exec 9>"$SWIFT_DATASET_ROOT_WRITER_LOCK"
flock -n 9 || exit 86
RUN="$SWIFT_DATASET_OUTPUT_ROOT/$SLURM_JOB_ID-$SLURM_STEP_ID"
mkdir -p "$RUN/tmp"
export TMPDIR="$RUN/tmp" SWIFT_INFER_DATASET_RUN_DIR="$RUN"
export JITTOR_HOME="$SWIFT_DATASET_CACHE_ROOT" JT_BUILD_CACHE_NAME="$SWIFT_DATASET_CACHE_NAME"
export JT_BUILD_CUDA_ARCHS=89 JT_USE_PARALLEL_OP_COMPILER=0 JT_CUDA_KERNEL_MATH=strict
export nvcc_path="$SWIFT_DATASET_NVCC"
export CUDA_VISIBLE_DEVICES=0 JITTOR_TORCH_SHIM=1 JT_USE_CUDA=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS=
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset HTTPS_PROXY HTTP_PROXY ALL_PROXY JITTOR_COMPAT_SOURCE JITTOR_TORCH_INDEPENDENT
printf 'job=%s step=%s pid=%s node=%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$$" "$(hostname)" > "$RUN/step.txt"
final=86
if "$SWIFT_DATASET_PYTHON" "$TASK/identity.py" before > "$RUN/identity-before.json"; then
  set +e
  timeout --signal=TERM --kill-after=30s 1200s "$SWIFT_DATASET_PYTHON" -m pytest -q -s \
    --junitxml="$RUN/junit.xml" \
    "$TASK/tests/test_public_swift_infer_local_dataset_cuda.py::test_public_swift_infer_stream_two_local_dataset_rows_cuda" \
    > "$RUN/pytest.log" 2>&1
  test_rc=$?
  set -e
  printf '%s\n' "$test_rc" > "$RUN/pytest-exit-code.txt"
  if "$SWIFT_DATASET_PYTHON" "$TASK/identity.py" after "$RUN/cli-runtime.json" > "$RUN/identity-after.json"; then
    if [[ "$test_rc" == 0 ]] && "$SWIFT_DATASET_PYTHON" "$TASK/junit_gate.py" "$RUN/junit.xml" > "$RUN/junit-gate.json"; then final=0; else final=1; fi
  else
    final=86
  fi
fi
printf '%s\n' "$final" > "$RUN/exit-code.txt"
find "$RUN" -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > "$RUN/SHA256SUMS"
exit "$final"
