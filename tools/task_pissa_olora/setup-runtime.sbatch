#!/usr/bin/env bash
#SBATCH --job-name=msw-c29-preflight
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29/runs/slurm-%j.out
set -euo pipefail
TASK=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-29
DOWNSTREAM="$TASK/source/downstream"
CORE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/core-vcs-source-507-depth1
CORE_SHA=507742d6c03fcad9a8609d078811dc5c4f7eea00
SWIFT_BASE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/envs/formal-candidate
SWIFT_SOURCE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/sources/swift-git-ff512877
CUPY_ROOT="$TASK/dependencies/cupy-cuda12x-13.6.0"
VENV="$TASK/venv"
CACHE="$TASK/cache/jittor-507742d-sm89"
RUN="$TASK/runs/preflight-$SLURM_JOB_ID"
mkdir -p "$RUN" "$TASK/home" "$TASK/cache/xdg"

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
if [[ ! -x "$VENV/bin/python" ]]; then
  "$SWIFT_BASE/bin/python" -m venv --system-site-packages "$VENV"
fi
PY="$VENV/bin/python"
VENV_SITE="$($PY -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
FORMAL_SITE="$SWIFT_BASE/lib/python3.11/site-packages"
test -d "$FORMAL_SITE"
printf '%s\n' "$FORMAL_SITE" > "$VENV_SITE/cuda29-formal-candidate.pth"
"$PY" -m pip install --no-deps --no-build-isolation --ignore-installed --report "$RUN/jittor-install-report.json" "$CORE"
"$PY" -m pip install --no-deps --no-build-isolation --ignore-installed --report "$RUN/compat-install-report.json" "$CORE/compat"
"$PY" -m pip install --no-deps --no-build-isolation --ignore-installed --editable "$DOWNSTREAM"
CUPY_WHEEL="$CUPY_ROOT/cupy_cuda12x-13.6.0-cp311-cp311-manylinux2014_x86_64.whl"
FASTRLOCK_WHEEL="$CUPY_ROOT/fastrlock-0.8.3-cp311-cp311-manylinux_2_5_x86_64.manylinux1_x86_64.manylinux_2_28_x86_64.whl"
printf '%s  %s\n' \
  '77ba6745a130d880c962e687e4e146ebbb9014f290b0a80dbc4e4634eb5c3b48' "$CUPY_WHEEL" \
  '04bb5eef8f460d13b8c0084ea5a9d3aab2c0573991c880c0a34a56bb14951d30' "$FASTRLOCK_WHEEL" > "$RUN/cupy-wheel-checksums.txt"
sha256sum --check "$RUN/cupy-wheel-checksums.txt"
"$PY" -m pip install --no-deps --no-index --ignore-installed --report "$RUN/cupy-install-report.json" \
  "$CUPY_WHEEL" "$FASTRLOCK_WHEEL"
if "$PY" -m pip check > "$RUN/pip-check.txt" 2>&1; then
  printf '{"status":"passed","known_conflicts":[]}\n' > "$RUN/pip-check-accepted.json"
else
  "$PY" - "$RUN/pip-check.txt" "$FORMAL_SITE" "$VENV_SITE" <<'PY'
import importlib.metadata as md, importlib.util, json, pathlib, sys
report, formal_site, venv_site = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]).resolve(), pathlib.Path(sys.argv[3]).resolve()
lines = [line.strip() for line in report.read_text().splitlines() if line.strip()]
known = 'jittor-torch 2.0.1 has requirement jittor==2.0.1, but you have jittor 2.0.2.'
old = md.distribution('jittor-torch')
current = md.distribution('jittor')
if lines != [known] or old.version != '2.0.1' or not pathlib.Path(old._path).resolve().is_relative_to(formal_site):
    raise RuntimeError(f'unexpected pip dependency diagnostics: {lines}')
if current.version != '2.0.2' or not pathlib.Path(current._path).resolve().is_relative_to(venv_site):
    raise RuntimeError(f'pinned local Jittor is not the active distribution: {current.version}, {current._path}')
if importlib.util.find_spec('jittor_torch') is not None:
    raise RuntimeError('legacy jittor_torch module is importable in the task environment')
report.with_name('pip-check-accepted.json').write_text(json.dumps({
    'status': 'passed_with_documented_legacy_metadata_conflict',
    'known_conflicts': lines,
    'legacy_distribution_path': str(pathlib.Path(old._path).resolve()),
    'legacy_module_selected': False,
    'legacy_module_import_name': 'jittor_torch',
    'active_jittor_version': current.version,
    'active_jittor_metadata_path': str(pathlib.Path(current._path).resolve()),
}, indent=2) + '\n')
PY
fi
"$PY" - <<'PY' > "$RUN/installed-identities.json"
import importlib.metadata as md, json, pathlib, sys, sysconfig
expected='507742d6c03fcad9a8609d078811dc5c4f7eea00'
core=pathlib.Path('/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-21/core-vcs-source-507-depth1')
source_commit=__import__('subprocess').check_output(['git','-C',str(core),'rev-parse','HEAD'],text=True).strip()
if source_commit != expected: raise RuntimeError(f'core source mismatch: {source_commit}')
out={'python':sys.version,'abi':sysconfig.get_config_var('SOABI'),'packages':{},'framework_source_commit':source_commit}
for name in ('jittor','jittor-compat','ms-swift','jittor-ms-swift'):
 d=md.distribution(name)
 direct=json.loads(d.read_text('direct_url.json') or '{}')
 out['packages'][name]={'version':d.version,'direct_url':direct,'metadata_path':str(d._path)}
 if name=='ms-swift':
  wanted='ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
  if not direct.get('url','').endswith(wanted): raise RuntimeError(f'ms-swift source mismatch: {direct}')
json.dump(out,open('/dev/stdout','w'),indent=2)
print()
PY
export CUDA_VISIBLE_DEVICES=0
export HOME="$TASK/home" TMPDIR="${SLURM_TMPDIR:-/tmp}/c29-$SLURM_JOB_ID" XDG_CACHE_HOME="$TASK/cache/xdg"
export JITTOR_HOME="$CACHE" CCACHE_DIR="$TASK/cache/ccache" CCACHE_NOHASHDIR=1 C29_CORE_SOURCE_PATH="$CORE" C29_SWIFT_SOURCE="$SWIFT_SOURCE" C29_CUPY_WHEEL_ROOT="$CUPY_ROOT"
CUDA_HOME=/home/xinshen/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
export CUDA_HOME nvcc_path="$CUDA_HOME/bin/nvcc" JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$CUDA_HOME/bin:$PATH"
test -x "$JT_BUILD_NVCC_PATH"
"$JT_BUILD_NVCC_PATH" --version | grep -q 'release 12.2, V12.2.140'
export JITTOR_TORCH_SHIM=1 backend_fallback=error use_cuda=1 use_parallel_op_compiler=0 DISABLE_MULTIPROCESSING=1
export MS_SWIFT_DELIVERY_RUNTIME=jittor
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$CCACHE_DIR"
"$PY" "$DOWNSTREAM/tools/task_pissa_olora/run_sft_cuda.py" --runtime-report "$RUN/runtime.json" --help > "$RUN/swift-sft-help.txt" 2>&1
grep -q 'usage: sft.py' "$RUN/swift-sft-help.txt"
grep -q -- '--tuner_backend' "$RUN/swift-sft-help.txt"
grep -q -- '--init_weights pissa' "$SWIFT_SOURCE/examples/train/tuners/pissa/train.sh"
grep -q -- '--init_weights olora' "$SWIFT_SOURCE/examples/train/tuners/olora/train.sh"
printf '{"task_id":"CUDA-29","phase":"runtime-and-public-cli-collection","job_id":"%s","status":"passed","cache_root":"%s"}\n' "$SLURM_JOB_ID" "$CACHE" > "$RUN/phase.json"
printf 'CUDA29_PREFLIGHT_PASSED %s\n' "$SLURM_JOB_ID"
