#!/usr/bin/env bash
#SBATCH --job-name=d-extra-ovisocr2-r1
#SBATCH --partition=s1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --time-min=00:20:00
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/server-codex/migration-20261108/workers/support-unit-sol-d/evidence/ovisocr2-extra-20261213/r1-reuse-got-r17/job-%j.batch.log
set -Eeuo pipefail
umask 077
BASE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
MIG=$BASE/server-codex/migration-20261108
TASK=$MIG/workers/support-unit-sol-d
META=$TASK/evidence/ovisocr2-extra-20261213/r1-reuse-got-r17
CORE=$TASK/runtime/got-meta-factories-38696f73-20261213-r17
ROOT=/tmp/support-unit-sol-d-got-bf16-r5-20261212
OUT=$META/job-$SLURM_JOB_ID
P=$BASE/tasks/ADAPTER-TUNER/env/bin/python
SOURCE=/home/xinshen/projects/ms-swift-cuda/jittor-lab/worktrees/support-unit-sol-f-swift-ff512877-20261208
F=$MIG/workers/support-unit-sol-f
B=$MIG/workers/support-unit-sol-b
MODEL=$F/private-assets/OvisOCR2/31d93d3981cc93eca8b1ccd05afead7a0ffd122d
TF_SITE=$BASE/tasks/DEPLOY-LORA-OFFICIAL-20261125/vllm29-env/lib/python3.11/site-packages
[[ ! -e $OUT ]]
mkdir "$OUT"
phase=cache-and-identity
finish() {
 local rc=$?
 printf 'job=%s\nphase=%s\nexit=%s\n' "$SLURM_JOB_ID" "$phase" "$rc" > "$OUT/exit-status.txt" || true
 if (( rc != 0 )); then printf '%s\n' "$ROOT" > "$OUT/retained-cache-path.txt" || true; fi
}
trap finish EXIT
test -f "$META/offline-runtime-preflight.json"
test "$(df -B1 --output=avail /tmp | tail -n 1)" -ge 21474836480
test "$(df -B1 --output=avail "$TASK" | tail -n 1)" -ge 1073741824
python3 - "$META" "$CORE" "$ROOT" "$OUT" <<'SNAPSHOT'
import pathlib,json,hashlib,sys,tarfile,shutil
meta,core,root,out=map(pathlib.Path,sys.argv[1:])
r=json.load((meta/'submission-readiness.json').open())
assert r['ready'] and r['CPU_import_and_original_collection_passed']
for name,sha in r['source_files'].items():assert hashlib.sha256((meta/name).read_bytes()).hexdigest()==sha,name
assert hashlib.sha256((meta/'source-identity-r17.json').read_bytes()).hexdigest()==r['core_identity_sha256']
identity=json.load((meta/'source-identity-r17.json').open())
for name,row in identity['files'].items():assert hashlib.sha256((core/name).read_bytes()).hexdigest()==row['after_sha256'],name
seed=meta/'offline-runtime-seed.tar.gz';assert hashlib.sha256(seed.read_bytes()).hexdigest()==r['seed_sha256']
if root.exists():
 assert not (root/'frozen-job-source').exists(), 'Cache already belongs to an execution'
 assert hashlib.sha256((root/'shim/torch/__init__.py').read_bytes()).hexdigest()==r['cache_bootstrap_sha256']
else:
 with tarfile.open(seed) as tf:
  for member in tf.getmembers():
   p=pathlib.PurePosixPath(member.name);assert not p.is_absolute() and '..' not in p.parts
  tf.extractall('/tmp')
code=root/'frozen-job-source';code.mkdir()
for name in r['source_files']:shutil.copy2(meta/name,code/name)
shutil.copy2(meta/'submission-readiness.json',out/'submission-readiness.json')
with tarfile.open(out/'job-source-snapshot.tar.gz','w:gz') as tf:
 for p in code.iterdir():tf.add(p,arcname=p.name,recursive=False)
SNAPSHOT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_SKIP_EXT_BUILD=1 JITTOR_CUDA_WHEEL_DISABLE=1
export JITTOR_SOURCE_ROOT="$CORE" JITTOR_HOME="$ROOT/jit"
export JITTOR_TORCH_CACHE_ROOT="$ROOT/torch" JITTOR_TORCH_RUNTIME_ROOT="$ROOT/runtime" JITTOR_TORCH_HOME="$ROOT/home"
export JT_BACKEND=cuda JT_USE_CUDA=1 JT_BUILD_CUDA_ARCHS=89 JT_CUDA_KERNEL_MATH=strict
export JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0 JT_USE_PARALLEL_OP_COMPILER=0 DISABLE_MULTIPROCESSING=1
export CUDA_HOME="$BASE/tasks/T04-GSPO-OFFICIAL-7B-20261124/shared-cuda13-v1/toolkit/nvidia/cu13"
export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" LD_LIBRARY_PATH="$CUDA_HOME/lib" LIBRARY_PATH="$CUDA_HOME/lib"
export TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/xdg" HF_HOME="$ROOT/hf" MODELSCOPE_CACHE="$ROOT/ms" TORCH_HOME="$ROOT/torch-home"
export CUDA_CACHE_PATH="$ROOT/cuda-driver" TRITON_CACHE_DIR="$ROOT/triton" TORCH_EXTENSIONS_DIR="$ROOT/torch-extensions"
mkdir -p "$ROOT/tmp"
mkdir -p "$ROOT"/{xdg,hf,ms,torch-home,cuda-driver,triton,torch-extensions,ATH-MaaS}
ln -s "$MODEL" "$ROOT/ATH-MaaS/OvisOCR2"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false

export D_GOT_CANONICAL_RESIZE_WORKER="$ROOT/frozen-job-source/canonical_resize_worker.py"
export D_GOT_CANONICAL_RESIZE_EVIDENCE="$OUT/canonical-CPU-resize-evidence"
export TRANSFORMERS_DISABLE_TORCH_CHECK=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export PYTHONPATH="$F/private-runtime/ovis-vision-deps-20261208:$ROOT/shim:$CORE/python:$TF_SITE:$B/private-runtime/sentencepiece-0.1.99:$B/private-runtime/pytest-vllm29:$SOURCE"
CODE=$ROOT/frozen-job-source
export D_OVIS_ORIGINAL_DRIVER="$CODE/original_driver.py"
export F_OVISOCR2_NODEID="$CODE/test_vision_original.py::test_ovis_ocr2"
export F_OVISOCR2_MEDIA="$F/private-assets/got-ocr-hf-media/ocr.png"
cd "$ROOT"
phase=GPU-gate-and-original
srun --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=4 --mem=32G --time=00:35:00 \
 bash "$CODE/run_gpu_step.sh" "$P" "$CODE" "$OUT" > "$OUT/step.console.log" 2>&1
phase=complete
