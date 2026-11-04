#!/usr/bin/env bash
#SBATCH --job-name=cuda28-dft-check
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:35:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28/newrepo-test/logs/dft-accept-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28/newrepo-test/logs/dft-accept-%j.err

set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-28/newrepo-test"
SOURCE="$TASK/source"
RUN_DIR="$TASK/runs/dft-accept-${SLURM_JOB_ID}"
BASE="$STATE/envs/formal-candidate"
PYTHON="$BASE/bin/python"
BASE_SITE="$BASE/lib/python3.11/site-packages"
CORE_SITE="$TASK/env/core-lock-c9c7b51e"
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0.5B
DATASET=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v4/train.jsonl
NODE='support/evidence/CUDA-28-tests/test_trainer_dft_regression.py::test_public_trainer_dispatches_dft_and_matches_native_oracle'

mkdir -p "$TASK/logs" "$RUN_DIR" "$TASK/tmp" "$TASK/cache/core-c9c7b51e-sm89/jittor" \
  "$TASK/cache/core-c9c7b51e-sm89/torch-shim" "$TASK/cache/core-c9c7b51e-sm89/torch-runtime" \
  "$TASK/cache/xdg" "$TASK/ccache" "$TASK/env"
test -x "$PYTHON"
test -f "$CORE_SITE/jittor-2.0.2.dist-info/direct_url.json"
test -f "$CORE_SITE/jittor_compat-2.0.2.dist-info/direct_url.json"
test -d "$MODEL"
test "$(wc -l < "$DATASET")" -eq 4
test "$(sha256sum "$DATASET" | awk '{print $1}')" = f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af

export PATH="$BASE/bin:$PATH"
export PYTHONPATH="$TASK/env:$SOURCE:$CORE_SITE:$BASE_SITE:$SOURCE/tools:$SOURCE/support/evidence/CUDA-28-tests"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export JITTOR_HOME="$TASK/cache/core-c9c7b51e-sm89/jittor"
export JITTOR_TORCH_CACHE_ROOT="$TASK/cache/core-c9c7b51e-sm89/torch-shim"
export JITTOR_TORCH_RUNTIME_ROOT="$TASK/cache/core-c9c7b51e-sm89/torch-runtime"
export XDG_CACHE_HOME="$TASK/cache/xdg" CCACHE_DIR="$TASK/ccache"
export JT_BUILD_CACHE_NAME=cuda28-newrepo-dft-c9c7b51e-sm89
export CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
export nvcc_path="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
export JT_USE_CUDA=1 JT_USE_PARALLEL_OP_COMPILER=0 JT_BUILD_CUDA_ARCHS=89 MAX_JOBS=1
export use_cuda=1 use_parallel_op_compiler=0 use_mpi=0 backend_fallback=error
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export CUDA28_MODEL="$MODEL" CUDA28_DATASET="$DATASET" CUDA28_SOURCE="$SOURCE"
export CUDA28_TEST_RECEIPT="$RUN_DIR/dft-regression.json"
export CUDA28_DFT_TRACE="$RUN_DIR/dft-dispatch.jsonl" CUDA28_DFT_PHASE=regression-test
mkdir -p "$TASK/tmp/${SLURM_JOB_ID}"
export TMPDIR="$TASK/tmp/${SLURM_JOB_ID}"
cp "$SOURCE/examples/train/full/cuda28_dft_trace.py" "$TASK/env/sitecustomize.py"

UTILS_CACHE="$JITTOR_HOME/.cache/jittor/jt2.0/g++11.5.0/py3.11.15/Linux-6.1.188-xcc/arch4dd62c4bba/4df324b761a2/cuda28-newrepo-dft-c9c7b51e-sm89/cfg1bd8b6cc"
PYTHON_INCLUDE=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261003-python311/python/cpython-3.11.15-linux-x86_64-gnu/include/python3.11
mkdir -p "$UTILS_CACHE"
/usr/bin/g++ "$CORE_SITE/jittor/src/utils/cache_compile.cc" "$CORE_SITE/jittor/src/utils/log.cc" \
  "$CORE_SITE/jittor/src/utils/tracer.cc" "$CORE_SITE/jittor/src/utils/jit_utils.cc" \
  "$CORE_SITE/jittor/src/utils/str_utils.cc" -Wall -Wno-unknown-pragmas -std=c++14 -fPIC \
  -march=native -fdiagnostics-color=always -lstdc++ -ldl -shared \
  -I"$CORE_SITE/jittor/src" -I"$CORE_SITE/jittor/backends/cuda" \
  -I"$PYTHON_INCLUDE" -O2 -o "$UTILS_CACHE/jit_utils_core.cpython-311-x86_64-linux-gnu.so"
sha256sum "$UTILS_CACHE/jit_utils_core.cpython-311-x86_64-linux-gnu.so" \
  | tee "$RUN_DIR/jit-utils-core.sha256"

cd "$TASK/core-source"
printf 'core_lock_source_commit=%s\n' "$(git rev-parse HEAD)"
"$PYTHON" -m pytest -q -s -p no:cacheprovider \
  --junitxml="$RUN_DIR/core-lock-regression.xml" \
  tests/runtime/test_lock.py::TestBuildLockIsShared::test_fork_child_cannot_enter_while_parent_holds_the_build_lock \
  tests/runtime/test_lock.py::TestBuildLockIsShared::test_fork_child_lock_reopen_failure_is_reported_without_releasing_parent \
  2>&1 | tee "$RUN_DIR/core-lock-regression.log"

cd "$SOURCE"
printf 'job=%s host=%s repo_commit=%s nodeid=%s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$(cat "$SOURCE/.codex-source-commit")" "$NODE"
printf 'exact_test_command=%s -m pytest -q -s -p no:cacheprovider --junitxml=%s %s\n' "$PYTHON" "$RUN_DIR/pytest-results.xml" "$NODE"
set -o pipefail
"$PYTHON" -m pytest -q -s -p no:cacheprovider --junitxml="$RUN_DIR/pytest-results.xml" "$NODE" 2>&1 | tee "$RUN_DIR/pytest.log"

export DFT_MODEL="$MODEL" DFT_DATASET="$DATASET" DFT_OUTPUT_DIR="$RUN_DIR/sft"
export CUDA28_DFT_PHASE=public-sft
bash "$SOURCE/examples/train/full/dft.sh" 2>&1 | tee "$RUN_DIR/public-dft-sft.log"

"$PYTHON" - "$RUN_DIR" <<'PY'
import json, math, os, pathlib, sys
run = pathlib.Path(sys.argv[1])
output = run / "sft"
states = list(output.rglob("trainer_state.json"))
args_files = list(output.rglob("args.json"))
if not states or not args_files:
    raise SystemExit("public DFT SFT did not save TrainerState and CLI args")
state = max((json.loads(p.read_text()) for p in states), key=lambda x: int(x.get("global_step", 0)))
args = json.loads(max(args_files, key=lambda p: p.stat().st_mtime_ns).read_text())
losses = [float(item["loss"]) for item in state.get("log_history", []) if "loss" in item]
if int(state.get("global_step", 0)) != 4:
    raise SystemExit(f"expected four public SFT steps, got {state.get('global_step')}")
if not losses or any(not math.isfinite(value) for value in losses):
    raise SystemExit(f"missing or non-finite public SFT losses: {losses}")
if args.get("tuner_type") != "full" or args.get("enable_dft_loss") is not True:
    raise SystemExit("public SFT did not save tuner_type=full and enable_dft_loss=true")
trace = run / "dft-dispatch.jsonl"
events = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()] if trace.is_file() else []
public_events = [event for event in events if event.get("phase") == "public-sft"]
public_trainer_calls = [event for event in public_events
                        if event.get("event") == "public_seq2seq_compute_loss_return"
                        and event.get("enable_dft_loss") is True]
if not public_trainer_calls:
    raise SystemExit("public SFT did not execute Seq2SeqTrainer.compute_loss with DFT enabled")
receipt = {
    "job_id": os.environ["SLURM_JOB_ID"], "host": os.environ["SLURMD_NODENAME"],
    "repository_commit": (pathlib.Path(os.environ["CUDA28_SOURCE"]) / ".codex-source-commit").read_text().strip(),
    "public_entry": "bash examples/train/full/dft.sh", "tuner_type": args["tuner_type"],
    "enable_dft_loss": args["enable_dft_loss"], "global_step": int(state["global_step"]),
    "finite_losses": losses, "public_dft_trace_events": len(public_events),
    "public_trainer_compute_loss_calls": len(public_trainer_calls),
    "public_trace_observed": any(e.get("enable_dft_loss") is True and e.get("dft_branch_entered") is True for e in public_events),
    "dataset_sha256": __import__("hashlib").sha256(pathlib.Path(os.environ["DFT_DATASET"]).read_bytes()).hexdigest(),
    "model": os.environ["DFT_MODEL"],
}
(run / "public-sft-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print(json.dumps(receipt, indent=2, sort_keys=True))
PY
echo CUDA28_NEWREPO_DFT_ACCEPTANCE_PASSED
