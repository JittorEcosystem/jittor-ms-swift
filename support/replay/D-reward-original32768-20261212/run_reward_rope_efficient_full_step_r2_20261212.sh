#!/usr/bin/env bash
set -Eeuo pipefail
PY="$1"
TASK="$2"
OUT="$3"
SOURCE="$4"
python3 - "$OUT/gpu-preflight.json" <<'GPU'
import csv,json,os,subprocess,sys
rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free,uuid','--format=csv,noheader,nounits'],text=True).splitlines()))
assert len(rows)==1,rows
name,total,free,uuid=[x.strip() for x in rows[0]]
r=dict(name=name,total_MiB=int(total),free_MiB=int(free),uuid=uuid,step=os.environ['SLURM_JOB_ID']+'.'+os.environ['SLURM_STEP_ID'],physical_gpu=os.environ['SLURM_STEP_GPUS'],required_free_MiB=18432,actual_gpus=1)
open(sys.argv[1],'w').write(json.dumps(r,indent=2)+chr(10))
assert '4090' in name and int(total)>=24000 and int(free)>=18432,r
GPU
"$PY" "$D_REWARD_JOB_CODE/gate_reward_private_math_components_r2_20261212.py" --out "$OUT/private-components" > "$OUT/private-components.console.log" 2>&1
exec "$PY" -m pytest -q -s -p asset_resolver -p reward_sdpa_full_jittor_observe_20261209 -p reward_private_math_pytest_plugin_r2_20261212 --junitxml="$OUT/official-junit.xml" "$SOURCE/tests/export/test_quant.py::test_reward_model"
