#!/usr/bin/env bash
#SBATCH --job-name=unit-d-reward-rope-efficient-full500
#SBATCH --partition=s2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --time-min=03:30:00
#SBATCH --nodelist=cscg-qh13
#SBATCH --output=/home/xinshen/_state/jittor-ms-swift-cuda-20261102/server-codex/migration-20261108/workers/support-unit-sol-d/evidence/reward-gptq-original/candidate-sdpa-full-%j.batch.log
set -Eeuo pipefail
umask 077
BASE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$BASE/server-codex/migration-20261108/workers/support-unit-sol-d"
SOURCE=/home/xinshen/projects/ms-swift-cuda/jittor-lab/worktrees/support-unit-sol-d-reward-full32768-sdpa-20261209
CORE="$TASK/runtime/reward-transpose-silu-38696f73-20261211"
ENV="$BASE/tasks/DEPLOY-LORA-OFFICIAL-20261125/vllm29-env"
ORACLE="$BASE/envs/oracle/lib/python3.11/site-packages"
D="$TASK/evidence/reward-gptq-original"
CACHE="/tmp/support-unit-sol-d-reward-rope-efficient-full-$SLURM_JOB_ID"
RETAINED_CACHE="/tmp/support-unit-sol-d-reward-rope-efficient-full-256867"
if [[ "$SLURMD_NODENAME" == cscg-qh13 && -d "$RETAINED_CACHE/jit" && -d "$RETAINED_CACHE/shim" ]]; then
 CACHE="$RETAINED_CACHE"
 echo "D_REUSE_MATCHING_UNCHANGED_CORE_CACHE=$CACHE"
fi
EXPORT_ROOT="/tmp/support-unit-sol-d-reward-export-$SLURM_JOB_ID"
EXPORT_MODEL="$EXPORT_ROOT/internlm2-1_8b-reward-gptq-int4"
MODEL="$TASK/runtime/reward-sdpa-full-model-20261209"
PERSIST="$D/candidate-sdpa-full-$SLURM_JOB_ID"
OUT="$PERSIST"
META="$TASK/evidence/reward-approved-math-20261210"
GATE_JOB=254379
python3 - "$CORE" "$META" "$GATE_JOB" <<'GATE'
import hashlib,json,sys
from pathlib import Path
core,meta=map(Path,sys.argv[1:3]);job=sys.argv[3];assert job.isdigit()
identity=json.load(open(meta/'source-identity.json'));layout=json.load(open(meta/'owned-dense-layout-source-identity.json'))
assert layout['approved'] and hashlib.sha256((meta/'source-identity.json').read_bytes()).hexdigest()==layout['parent_identity_sha256']
tri=json.load(open(meta/'triangular-result-layout-source-identity.json'))
chain=json.load(open(meta/'transpose-chain-layout-source-identity.json'))
full=json.load(open(meta/'transpose-silu-full-source-identity.json'))
assert str(core)==full['core'] and full['parent']==chain['core'] and chain['parent']==tri['core']
assert full['inherited_transpose_identity_sha256']==hashlib.sha256((meta/'transpose-chain-layout-source-identity.json').read_bytes()).hexdigest()
newgate=meta/'transpose-chain-gate-255833'
for rel in ['layout-regression/report.json','jittor/regression-report.json','jittor/frozen-inverse-gate.json','jittor/same-stage-first4arrays-gate.json']:
 report=json.load(open(newgate/rel));assert report['passed'] and report['step']=='255833.0'
for name,r in {**identity['files'],**layout['files'],**tri['files'],**chain['files'],**full['files']}.items():assert hashlib.sha256((core/name).read_bytes()).hexdigest()==r['after_sha256'],name
for name,h in identity['retained_internlm2_unfused'].items():
 expected=full['files'][name]['after_sha256'] if name in full['files'] else (chain['files'][name]['after_sha256'] if name in chain['files'] else h)
 assert hashlib.sha256((core/name).read_bytes()).hexdigest()==expected,name
old=meta/'job-253688'
for rel in ['arithmetic-cuda/report.json','frozen-original32768/report.json']:
 r=json.load(open(old/rel));assert r['passed'] and not r['failures'] and r['fallback']==0 and r['step']=='253688.0'
gate=meta/('owned-dense-layout-r2-job-'+job)
for side,step in [('native','254329.0'),('jittor',job+'.0')]:
 r=json.load(open(gate/side/'layout-regression/report.json'));assert r['passed'] and r['step']==step and r['gpus']==1
r=json.load(open(gate/'jittor/capture/report.json'))
assert r['native_H_bitwise_gate'] and r['fallback']==0 and r['staged_equals_actual_H'] and r['step']==job+'.0'
assert r['records']['actual_H']['values_sha256']=='914475aceeb20eaf32b5ccea5f07cfe2d13cfacb68ef5acfeb0a4b4d42881d45'
assert r['records']['actual_scaled_left']['values_sha256']=='00ed92bb28b95b10ef843b8a8d4cf141bc817f054573feb0e2edbf1e3645a3a3'
assert r['nsamples']==1 and r['input_shape']==[1,32768,2048] and r['float32_matmul_precision']=='highest' and not r['tf32']
GATE
python3 - "$META/standalone-libs-20261212/libd_reward_sleef_pow_dispatch.so" <<'CPU_ISA'
import ctypes,sys
lib=ctypes.CDLL(sys.argv[1]);assert lib.d_sleef_cpu_available(),'CPU math ISA prerequisite'
print('D_CPU_POW_VECTOR_WIDTH',lib.d_sleef_vector_width())
CPU_ISA
test "$(git -C "$SOURCE" rev-parse HEAD)" = 6ab4e8934ca0d85720344ddc79827af960d28247
echo "8539fdab3ec359d8c67dcd424e3799ac52ae9a3edbb4d8a8c110fac228ed2f50  $SOURCE/tests/export/test_quant.py" | sha256sum -c -
NODE_FREE=$(df -B1 --output=avail /tmp | tail -n 1)
PERSIST_FREE=$(df -B1 --output=avail "$TASK" | tail -n 1)
echo "D_REWARD_STORAGE_GATE node_tmp_avail_bytes=$NODE_FREE persistent_avail_bytes=$PERSIST_FREE required_tmp_bytes=107374182400 required_persistent_bytes=67108864"
if (( NODE_FREE < 107374182400 || PERSIST_FREE < 67108864 )); then
 echo 'D_REWARD_STORAGE_GATE failed before CUDA; preserve evidence and do not run original' >&2
 exit 75
fi
mkdir -p "$CACHE"
mkdir "$EXPORT_ROOT"
mkdir -p "$OUT" "$EXPORT_ROOT/Shanghai_AI_Laboratory" "$CACHE"/{tmp,xdg,hf,ms,torch,jit,shim,pinned-deps,assets}
CODE="$CACHE/frozen-job-source-$SLURM_JOB_ID"
python3 - "$META" "$CODE" "$OUT" <<'SNAPSHOT'
import hashlib,json,pathlib,shutil,sys,tarfile
meta,code,out=map(pathlib.Path,sys.argv[1:]);code.mkdir()
source=meta/'rope-efficient-full500-offline-readiness-r2-20261212.json'
r=json.load(source.open())
for name,sha in r['source_files'].items():
 p=meta/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==sha,name
 shutil.copy2(p,code/name)
shutil.copy2(source,out/'input-readiness.json')
with tarfile.open(out/'job-source-snapshot.tar.gz','w:gz') as archive:
 for p in sorted(code.iterdir()):archive.add(p,arcname=p.name,recursive=False)
SNAPSHOT
export D_REWARD_JOB_CODE="$CODE"

cleanup() {
 local rc=$?
 if (( rc == 0 )); then
  rm -rf -- "$CACHE" || rc=74
 else
  echo "D_FAILED_PRIVATE_CACHE_PRESERVED=$CACHE" >&2
  printf '%s\n' "$CACHE" > "$OUT/failed-cache-path.txt" || true
 fi
 return "$rc"
}
trap cleanup EXIT
ln -s "$MODEL" "$EXPORT_ROOT/Shanghai_AI_Laboratory/internlm2-1_8b-reward"
echo "6e7256f52877137d3f21407dc587ba5496f2521d9130e9a74e8c134c17c075bf  $MODEL/modeling_internlm2.py" | sha256sum -c -
echo "cd004834ae3f08ea9392a8466b79df1f9b5a0f3d55146dabb8c0782bf0654f7b  $SOURCE/swift/pipelines/export/quant.py" | sha256sum -c -
echo "b0cbcdad5899d93dd653a4bf7fdf65e1d9668aaf61c0d5d41be1529e96b902ea  $MODEL/model-00001-of-00002.safetensors" | sha256sum -c -
echo "6421a9ec59b5e7b127c1b99fb80b88e5e013a9f2769a2f3000b8c99c99ad4630  $MODEL/model-00002-of-00002.safetensors" | sha256sum -c -
for name in transformers tokenizers huggingface_hub peft accelerate safetensors; do
 ln -s "$ORACLE/$name" "$ORACLE/$name"-*.dist-info "$CACHE/pinned-deps/"
done
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPYCACHEPREFIX="$CACHE/pycache"
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_SKIP_EXT_BUILD=1 JITTOR_CUDA_WHEEL_DISABLE=1
export JITTOR_SOURCE_ROOT="$CORE" JT_CUDA_KERNEL_MATH=strict JT_BUILD_CUDA_ARCHS=89 JT_BACKEND=cuda JT_USE_CUDA=1 JT_BUILD_USE_MKL=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
export CUDA_HOME="$BASE/tasks/T04-GSPO-OFFICIAL-7B-20261124/shared-cuda13-v1/toolkit/nvidia/cu13"
export JT_BUILD_NVCC_PATH="$CUDA_HOME/bin/nvcc" LD_LIBRARY_PATH="$CUDA_HOME/lib" LIBRARY_PATH="$CUDA_HOME/lib"
export NVCC_PREPEND_FLAGS="-L$CUDA_HOME/lib"
export JITTOR_HOME="$CACHE/jit" JITTOR_TORCH_CACHE_ROOT="$CACHE/torch-cache" JITTOR_TORCH_RUNTIME_ROOT="$CACHE/runtime" JITTOR_TORCH_HOME="$CACHE/torch-home"
export TMPDIR="$CACHE/tmp" XDG_CACHE_HOME="$CACHE/xdg" HF_HOME="$CACHE/hf" MODELSCOPE_CACHE="$CACHE/ms" TORCH_HOME="$CACHE/torch"
export TRITON_CACHE_DIR="$CACHE/triton" CUDA_CACHE_PATH="$CACHE/cuda-driver" TORCH_EXTENSIONS_DIR="$CACHE/torch-extensions"
mkdir -p "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export HF_DATASETS_CACHE="$CACHE/hf/datasets" HUGGINGFACE_HUB_CACHE="$CACHE/hf/hub"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export SUPPORT_UNIT_D_REWARD_ASSET_TRACE="$OUT/asset-trace.jsonl" D_REWARD_FULL_OBSERVE="$OUT/model-device-and-forward.jsonl"
deploy_ok=0
for attempt in 1 2 3; do
 set +e
 PYTHONPATH="$CORE/python" "$ENV/bin/python" -m jittor.compat.shim.deploy --target "$CACHE/shim" > "$OUT/shim-deploy-$attempt.log" 2>&1
 deploy_rc=$?
 set -e
 if (( deploy_rc == 0 )); then deploy_ok=1; break; fi
 if (( deploy_rc == 3 && attempt < 3 )) && grep -Fq 'jit_utils was rebuilt and cannot be reloaded in this process' "$OUT/shim-deploy-$attempt.log"; then continue; fi
 cat "$OUT/shim-deploy-$attempt.log" >&2
 exit "$deploy_rc"
done
test "$deploy_ok" -eq 1
export D_REWARD_SLEEF_LIBRARY="$META/standalone-libs-20261212/libd_reward_sleef_pow_dispatch.so" D_REWARD_SLEEF_SHA256=88e4e34e938e5bfccbabec460cfdbef8c283cbeb4a58476267d0f89b0cb888d0
export D_REWARD_EFFICIENT_LIBRARY="$META/standalone-libs-20261212/libd_reward_efficient_f16_r2.so" D_REWARD_EFFICIENT_SHA256=5c0439499f3e02dd76fdb2ca4b4b1672589436df2873140364c55f7f1bf0c8db
export D_REWARD_PRIVATE_MATH_REPORT="$OUT/private-math-original-export.json" D_REWARD_CALIBRATION_FRAME_REPORT="$OUT/original-calibration-frame.json"
export PYTHONPATH="$CODE:$META:$BASE/tasks/CUDA-18/test-acceptance-20261105/overrides/sentencepiece-0.2.0:$CACHE/shim:$CORE/python:$CACHE/pinned-deps:$D:$BASE/tasks/DEPLOY-QUANTIZE-BERT-GPTQ-OFFICIAL-20261125/python:$BASE/tasks/DEPLOY-QUANTIZE-BERT-GPTQ-OFFICIAL-20261125/deps/gptqmodel-2.2.0:$SOURCE:$ENV/lib/python3.11/site-packages:$ORACLE"
cd "$EXPORT_ROOT"
ln -s "$D/candidate-sdpa-full-256109/silu-gate" "$OUT/silu-gate"
{
 scontrol show job -o "$SLURM_JOB_ID"
 git -C "$SOURCE" rev-parse HEAD
 sha256sum "$META/source-identity.json" "$META/owned-dense-layout-source-identity.json"
 sha256sum "$SOURCE/tests/export/test_quant.py" "$D/reward_sdpa_full_jittor_observe_20261209.py" "$MODEL/modeling_internlm2.py"
 nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv,noheader
} > "$OUT/identity.log"
srun --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --mem=96G --time=03:30:00 \
 timeout --signal=TERM --kill-after=30s 12420s \
 "$ENV/bin/python" "$TASK/evidence/fp8-original/run_frozen_l2_observed.py" \
 --poll-ms 500 --summary "$OUT/process-tree-observer.json" -- \
 bash "$CODE/run_reward_rope_efficient_full_step_r2_20261212.sh" "$ENV/bin/python" "$TASK" "$OUT" "$SOURCE" > "$OUT/official.console.log" 2>&1

# Export Step.0 is complete. Reuse the same allocation for independent Native-Torch artifact scoring.
PYTHON="$BASE/envs/oracle/bin/python"
DEPS="$BASE/tasks/DEPLOY-QUANTIZE-BERT-GPTQ-OFFICIAL-20261125"
SCORE_OUT="$D/original32768-candidate500-$SLURM_JOB_ID"
mkdir "$SCORE_OUT"
NATIVE_PATH="$BASE/tasks/CUDA-18/test-acceptance-20261105/overrides/sentencepiece-0.2.0:$D:$DEPS/python:$DEPS/deps/gptqmodel-2.2.0:$SOURCE"
python3 - "$SLURM_JOB_ID" <<'ACCOUNTING'
import subprocess,sys,time
job=sys.argv[1]+'.0'
for attempt in range(12):
 rows=subprocess.check_output(['sacct','-j',job,'--format=JobIDRaw,State,ExitCode','-n','-P'],text=True).splitlines()
 selected=[x.split('|') for x in rows if x.startswith(job+'|')]
 if selected and selected[0][1:3]==['COMPLETED','0:0']:break
 if selected and selected[0][1] not in ['RUNNING','COMPLETING']:raise RuntimeError(selected)
 time.sleep(5)
else:raise RuntimeError('Step accounting not finalized; preserve export and verify later, do not recompute')
ACCOUNTING
env -u LD_LIBRARY_PATH -u LIBRARY_PATH -u NVCC_PREPEND_FLAGS JITTOR_TORCH_SHIM=0 PYTHONPATH="$NATIVE_PATH" "$PYTHON" "$CODE/verify_reward_original32768_candidate_scratch_export_20261212.py" --root "$D" --job "$SLURM_JOB_ID" --artifact-dir "$EXPORT_MODEL" > "$SCORE_OUT/export-verification.log"
"$PYTHON" - "$PERSIST/candidate-original32768-export-verification.json" "$SCORE_OUT/verified-export-env.sh" "$SLURM_JOB_ID" <<'EXPORT_HASHES'
import json,shlex,sys
r=json.load(open(sys.argv[1]));assert r['step']==sys.argv[3]+'.0' and r['status']=='candidate_original32768_export_verified_only_frozen500_pending'
with open(sys.argv[2],'x') as f:
 for key,name in [('D_EXPORT_CONFIG_SHA','config.json'),('D_EXPORT_WEIGHT_SHA','model.safetensors')]:
  value=r['files'][name]['sha256'];assert len(value)==64;f.write(key+'='+shlex.quote(value)+'\n')
EXPORT_HASHES
source "$SCORE_OUT/verified-export-env.sh"
set +e
srun --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --mem=64G --time=00:12:00 \
 env -u LD_LIBRARY_PATH -u LIBRARY_PATH -u NVCC_PREPEND_FLAGS JITTOR_TORCH_SHIM=0 PYTHONPATH="$NATIVE_PATH" \
 "$PYTHON" "$TASK/evidence/fp8-original/run_frozen_l2_observed.py" --poll-ms 500 --summary "$SCORE_OUT/process-tree-observer.json" -- \
 "$PYTHON" "$D/score_frozen_l2_original32768_exports_20261209.py" --side jittor \
 --export-dir "$EXPORT_MODEL" --config-sha256 "$D_EXPORT_CONFIG_SHA" --weight-sha256 "$D_EXPORT_WEIGHT_SHA" \
 --output "$SCORE_OUT/jittor.jsonl" > "$SCORE_OUT/scorer.console.log" 2>&1
score_rc=$?
set -e
eval_rc=0
if (( score_rc == 0 )); then
set +e
env -u LD_LIBRARY_PATH JITTOR_TORCH_SHIM=0 PYTHONPATH="$NATIVE_PATH" "$PYTHON" "$D/evaluate_l2_score_artifacts.py" \
 --encoded "$D/holdout-hh-rlhf-09be8c5/reward-500-encoded-inputs.jsonl" \
 --reference "$D/l2-scores-241066/reference.jsonl" --native "$D/original32768-native500-251948/native.jsonl" \
 --jittor "$SCORE_OUT/jittor.jsonl" --output "$SCORE_OUT/frozen500-original32768-comparison.json" > "$SCORE_OUT/comparison.console.log" 2>&1
eval_rc=$?
set -e
fi
# Collect the finished new artifact even if its scorer/quality check failed.
python3 - "$PERSIST" "$EXPORT_MODEL" "$SLURM_JOB_ID" <<'REQUEST'
import json,os,pathlib,sys
out,model=map(pathlib.Path,sys.argv[1:3]);job=sys.argv[3]
r=json.load(open(out/'candidate-original32768-export-verification.json'))
request=dict(job=job,artifact_dir=str(model),files=r['files'])
tmp=out/'.scratch-transfer-request.tmp';tmp.write_text(json.dumps(request,indent=2)+'\n');os.replace(tmp,out/'scratch-transfer-request.json')
REQUEST
for attempt in {1..120}; do
 if [[ -f "$PERSIST/scratch-collector-verified.json" ]]; then break; fi
 if [[ -f "$PERSIST/scratch-collector-failed.json" ]]; then
  cat "$PERSIST/scratch-collector-failed.json" >&2
  exit 76
 fi
 sleep 5
done
test -f "$PERSIST/scratch-collector-verified.json"
if (( score_rc != 0 )); then exit "$score_rc"; fi
if (( eval_rc != 0 )); then exit "$eval_rc"; fi
env -u LD_LIBRARY_PATH JITTOR_TORCH_SHIM=0 PYTHONPATH="$NATIVE_PATH" "$PYTHON" "$CODE/audit_reward_original_full500_scratch_r2_20261212.py" --root "$D" --job "$SLURM_JOB_ID" > "$SCORE_OUT/root-independent-audit.console.log" 2>&1
python3 - "$SCORE_OUT/frozen500-original32768-comparison.json" <<'QUALITY'
import json,sys
r=json.load(open(sys.argv[1]));assert r['n_pairs']==500 and r['frozen_metric_budget_met'],r
print(json.dumps(r,indent=2))
QUALITY
