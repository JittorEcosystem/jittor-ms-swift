#!/usr/bin/env bash
#SBATCH --job-name=cuda28-dft-preflight
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=cscg-qh17
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28/logs/preflight-%j.log

set -euo pipefail

ROOT=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-28
CORE="$ROOT/source/core"
DOWNSTREAM="$ROOT/source/downstream"
SWIFT_VCS="$ROOT/source/swift-vcs.git"
SWIFT_SOURCE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/sources/swift-git-ff512877
BASE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/venv
VENV="$ROOT/venv"
SHARED_SITE_BASE="$BASE/lib/python3.11/site-packages"
SHARED_SITE_FORMAL=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate/lib/python3.11/site-packages
CACHE_ROOT="$ROOT/cache/jittor-f829-ff512-sm89"
CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
MODEL=/home/xinshen/.cache/modelscope/hub/models/Qwen/Qwen2-0.5B
DATASET=/home/xinshen/projects/ms-swift-cuda/jittor-lab/_state/ms-swift-cuda/20261004-qwen2-sft-v4/train.jsonl

mkdir -p "$ROOT/logs" "$ROOT/output" "$CACHE_ROOT" "$ROOT/ccache"
rm -rf "$VENV"
"$BASE/bin/python" -m venv --system-site-packages "$VENV"
test "$(git -C "$CORE" rev-parse HEAD)" = f82913e38fbf0487e64a898449a75e1021e520c4
test "$(git -C "$DOWNSTREAM" rev-parse HEAD)" = ebc275bc18fab10c84df655c8c8bbb38bec73ccd
test "$(git -C "$SWIFT_SOURCE" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
test "$(git --git-dir="$SWIFT_VCS" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
test -r "$MODEL/config.json" && test -r "$MODEL/model.safetensors" && test -r "$DATASET"
test "$(wc -l < "$DATASET" | tr -d ' ')" = 4
test "$(sha256sum "$DATASET" | awk '{print $1}')" = f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af

printf 'HOST=%s\n' "$(hostname)"
printf 'PYTHON=%s\n' "$($BASE/bin/python -V)"
printf 'PYTHON_ABI=%s\n' "$($BASE/bin/python -c 'import sysconfig; print(sysconfig.get_config_var("SOABI"))')"
printf 'CACHE_ROOT=%s\n' "$(realpath "$CACHE_ROOT")"
export CUDA_HOME nvcc_path="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
test -x "$nvcc_path"
nvidia-smi --query-gpu=name,uuid,memory.total,compute_cap --format=csv
nvcc --version | tail -n 1
g++ --version | head -n 1

export PIP_DISABLE_PIP_VERSION_CHECK=1
"$VENV/bin/python" -m pip install --no-deps --no-build-isolation "$CORE" 2>&1 | tee "$ROOT/logs/install-core.log"
"$VENV/bin/python" -m pip install --no-deps --no-build-isolation "$CORE/compat" 2>&1 | tee "$ROOT/logs/install-compat.log"
"$VENV/bin/python" -m pip install --no-deps --no-build-isolation "$SWIFT_SOURCE" 2>&1 | tee "$ROOT/logs/install-swift.log"
"$VENV/bin/python" -m pip install --no-deps --no-build-isolation "$DOWNSTREAM" 2>&1 | tee "$ROOT/logs/install-downstream.log"
# Install the CLI dependency closure into the task venv; the shared CUDA-21
# base remains untouched and already-satisfied packages are reused.
"$VENV/bin/python" -m pip install 'modelscope==1.40.2' 2>&1 | tee "$ROOT/logs/install-modelscope.log"
NATIVE_TORCH_WHEEL="$(find "$ROOT/native-wheel" -maxdepth 1 -type f -name 'torch-2.11.0+cpu-*.whl' -print -quit)"
test -n "$NATIVE_TORCH_WHEEL"
sha256sum "$NATIVE_TORCH_WHEEL" | tee "$ROOT/logs/native-torch-wheel.sha256"
rm -rf "$ROOT/native-torch"
"$VENV/bin/python" -m pip install --no-deps --target "$ROOT/native-torch" "$NATIVE_TORCH_WHEEL" \
  2>&1 | tee "$ROOT/logs/install-native-torch.log"

SITE="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export PYTHONPATH="$SITE:$SHARED_SITE_BASE:$SHARED_SITE_FORMAL"
"$VENV/bin/python" - "$SITE" "$ROOT" <<'PY'
import hashlib
import base64
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

site, root = map(Path, sys.argv[1:])
expected = {
    'jittor': 'f82913e38fbf0487e64a898449a75e1021e520c4',
    'jittor-compat': 'f82913e38fbf0487e64a898449a75e1021e520c4',
    'ms-swift': 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2',
    'jittor-ms-swift': 'ebc275bc18fab10c84df655c8c8bbb38bec73ccd',
}
result = {}
for name, commit in expected.items():
    dist = metadata.distribution(name)
    direct = json.loads(dist.read_text('direct_url.json'))
    checked = mismatched = 0
    for entry in dist.files or ():
        digest = entry.hash
        if not digest:
            continue
        path = Path(dist.locate_file(entry))
        if not path.is_file() and str(entry).endswith('/bin/' + Path(str(entry)).name):
            path = site / 'bin' / Path(str(entry)).name
        if not path.is_file():
            mismatched += 1
            continue
        checked += 1
        h = hashlib.new(digest.mode)
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
        actual = base64.urlsafe_b64encode(h.digest()).decode('ascii').rstrip('=')
        if actual != digest.value:
            mismatched += 1
    if not checked or mismatched:
        raise SystemExit(f'{name} RECORD hashes invalid: checked={checked}, mismatched={mismatched}')
    result[name] = {'version': dist.version, 'source_commit': commit, 'direct_url': direct,
                    'record_hashes_checked': checked, 'record_hash_mismatches': mismatched}
(root / 'install-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, sort_keys=True))
PY

# Executing the CLI imports the Torch shim and may start first-use compilation.
# Exercise its parser only inside cuda28_train.sbatch, after a cold-JIT lease.
for option in enable_dft_loss tuner_type max_steps max_length save_strategy; do
  grep -R -q -- "$option" "$SWIFT_SOURCE/swift"
done
printf 'PACKAGES_AND_RECORDS_READY; CLI invocation is deferred to the leased train job\n'
