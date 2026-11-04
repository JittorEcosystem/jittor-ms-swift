#!/usr/bin/env bash
#SBATCH --job-name=msw-cuda26-preflight
#SBATCH --partition=s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-26/logs/preflight-%j.out
#SBATCH --error=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-26/logs/preflight-%j.err
set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-26"
SRC="$STATE/source-audit/CUDA-26/downstream"
CORE_REPO="$STATE/source-audit/CUDA-26/core.git"
CORE=f82913e38fbf0487e64a898449a75e1021e520c4
DOWNSTREAM=$(git -C "$SRC" rev-parse HEAD)
BASE="$STATE/envs/formal-candidate"
OVERLAY="$TASK/envs/formal-candidate-f829"
SITE="$OVERLAY/lib/python3.11/site-packages"
PYTHON="$BASE/bin/python"
mkdir -p "$TASK/logs" "$SITE" "$OVERLAY/lib/bin" "$TASK/home" "$TASK/tmp"
mkdir -p "$TASK/cache/jittor-f829-cp311-cu122-sm89"/{jittor,shim,runtime,xdg}
JIT_ROOT=$(realpath -e "$TASK/cache/jittor-f829-cp311-cu122-sm89")
case "$JIT_ROOT" in "$TASK"/*) ;; *) echo "JIT cache escaped task root: $JIT_ROOT" >&2; exit 2 ;; esac
export PATH="$OVERLAY/lib/bin:$BASE/bin:$PATH"

python3 - "$CORE_REPO" "$CORE" "$SRC" "$DOWNSTREAM" <<'PY'
import subprocess, sys
for repo, commit in ((sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])):
    subprocess.run(["git", "-C", repo, "cat-file", "-e", commit + "^{commit}"], check=True)
    print(repo, subprocess.check_output(["git", "-C", repo, "show", "-s", "--format=%H %T", commit], text=True).strip())
PY

# Install the exact public Git commits into a task-local overlay from the
# already-transferred bundles; do not alter the shared formal-candidate env.
"$PYTHON" -m pip install --disable-pip-version-check --no-deps --no-build-isolation --upgrade \
  --target "$SITE" "git+file://$CORE_REPO@$CORE" \
  "git+file://$CORE_REPO@$CORE#subdirectory=compat" \
  "git+file://$SRC@$DOWNSTREAM"

# jieba is needed by Swift's public NLG metric. Install its existing wheel into
# the task-local overlay with networking disabled.
JIEBA_WHEEL=/home/xinshen/.cache/pip/wheels/ac/60/cf/538a1f183409caf1fc136b5d2c2dee329001ef6da2c5084bef/jieba-0.42.1-py3-none-any.whl
test -f "$JIEBA_WHEEL"
sha256sum "$JIEBA_WHEEL" | tee "$TASK/logs/jieba-wheel.sha256"
"$PYTHON" -m pip install --disable-pip-version-check --no-index --no-deps \
  --target "$SITE" "$JIEBA_WHEEL"
if [[ -d "$SITE/bin" ]]; then cp -a "$SITE/bin/." "$OVERLAY/lib/bin/"; fi

export PYTHONPATH="$SITE:$BASE/lib/python3.11/site-packages"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
export JITTOR_TORCH_SKIP_EXT_BUILD=1
"$PYTHON" - "$TASK/logs/preflight-%j.json" "$CORE" "$DOWNSTREAM" <<'PY'
import importlib.metadata as md, json, pathlib, sys
out, core, downstream = pathlib.Path(sys.argv[1].replace("%j", __import__("os").environ["SLURM_JOB_ID"])), sys.argv[2], sys.argv[3]
expected = {"jittor": core, "jittor-compat": core, "jittor-ms-swift": downstream}
actual = {}
for name, pin in expected.items():
    dist = md.distribution(name)
    receipt = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = receipt.get("vcs_info", {}).get("commit_id")
    if commit != pin:
        raise SystemExit(f"{name}: VCS commit {commit!r} != {pin}")
    actual[name] = {"version": dist.version, "direct_url": receipt}
for name in ("ms-swift", "transformers", "peft", "accelerate", "datasets", "jieba", "nltk", "rouge"):
    actual[name] = {"version": md.version(name)}
out.write_text(json.dumps({"status":"passed","distributions":actual}, indent=2, sort_keys=True)+"\n")
print(out)
PY

"$PYTHON" "$SRC/tools/task_base_to_chat/static_preflight.py" \
  --upstream-source "$SRC/upstream/snapshot/source" \
  --installed-source "$BASE/lib/python3.11/site-packages" \
  --output "$TASK/logs/swift-source-preflight-$SLURM_JOB_ID.json"
printf '%s\n' "$JIT_ROOT" > "$TASK/logs/jit-cache-root-$SLURM_JOB_ID.txt"
printf '%s\n' "$(g++ -dumpfullversion -dumpversion)" > "$TASK/logs/gxx-version-$SLURM_JOB_ID.txt"
"$STATE/envs/formal-candidate/bin/python" -c 'import sys; print(sys.implementation.cache_tag)' > "$TASK/logs/python-abi-$SLURM_JOB_ID.txt"
echo "PREFLIGHT_PASSED job=$SLURM_JOB_ID downstream=$DOWNSTREAM core=$CORE jit_root=$JIT_ROOT"
