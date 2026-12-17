"""Validate finished original GPU export evidence and serialized four-array groups."""
import argparse,collections,datetime,hashlib,json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from safetensors import safe_open
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--job',required=True);p.add_argument('--artifact-dir',type=Path);a=p.parse_args()
r=a.root;d=r/f'candidate-sdpa-full-{a.job}';model=a.artifact_dir or d/'work/internlm2-1_8b-reward-gptq-int4'
step=f'{a.job}.0';states=subprocess.check_output(['sacct','-j',step,'--format=JobIDRaw,State,ExitCode,AllocTRES','-n','-P'],text=True)
rows=[s.split('|') for s in states.splitlines() if s.startswith(step+'|')];assert len(rows)==1 and rows[0][1:3]==['COMPLETED','0:0'],states
assert 'gres/gpu=1' in rows[0][3],states
junit=ET.parse(d/'official-junit.xml').getroot();cases=junit.findall('.//testcase');assert len(cases)==1 and not any(c.find(x) is not None for c in cases for x in ['failure','error','skipped'])
events=[json.loads(x) for x in (d/'model-device-and-forward.jsonl').read_text().splitlines()];terminal=[v for v in events if v['event']=='terminal'];assert len(terminal)==1;terminal=terminal[0]
assert terminal['pytest_exit']==0 and terminal['fallback']==0 and terminal['distinct_decoder_modules']==24 and terminal['full32768_forwards']==144 and terminal['decoder_forwards']==144,terminal
args=[v['values'] for v in events if v['event']=='original_arguments'];assert len(args)==1;args=args[0]
assert args['max_length']==32768 and args['quant_n_samples']==256 and args['quant_batch_size']==1 and args['seed']==args['data_seed']==42
assert args['dataset']==['AI-ModelScope/alpaca-gpt4-data-zh#1000','AI-ModelScope/alpaca-gpt4-data-en#1000']
observer=json.loads((d/'process-tree-observer.json').read_text());assert observer['slurm_step_id']==step and observer['scorer_exit_code']==0
native=r/'native-sdpa-full-251902/work/internlm2-1_8b-reward-gptq-int4'
native_digest=hashlib.sha256()
with (native/'model.safetensors').open('rb') as stream:
 for chunk in iter(lambda:stream.read(8*1024*1024),b''):native_digest.update(chunk)
assert native_digest.hexdigest()=='dffed1823d9db0c28dfcbbe29433574b14e15d693b1f861b5435a9ea5fafb7eb'
arrays={};groups=collections.Counter();float_values=0;first_difference=None
with safe_open(str(model/'model.safetensors'),framework='np') as got,safe_open(str(native/'model.safetensors'),framework='np') as expected:
 assert set(got.keys())==set(expected.keys()) and len(got.keys())==531
 for key in sorted(got.keys()):
  v=got.get_tensor(key);ref=expected.get_slice(key);assert list(v.shape)==ref.get_shape(),key
  kind=key.rsplit('.',1)[-1]
  if np.issubdtype(v.dtype,np.floating):assert np.isfinite(v).all(),key;float_values+=v.size
  if kind in ['qweight','qzeros','scales','g_idx']:
   groups[kind]+=1
   if kind=='scales':assert (v>0).all(),key
   else:assert v.dtype==np.int32,(key,v.dtype)
   ref_value=expected.get_tensor(key);assert ref_value.dtype==v.dtype,(key,ref_value.dtype,v.dtype)
   different=v!=ref_value;count=int(np.count_nonzero(different))
   arrays[key]=dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.tobytes()).hexdigest(),native_sha256=hashlib.sha256(ref_value.tobytes()).hexdigest(),min=float(v.min()),max=float(v.max()),different_stored_elements=count,stored_elements=int(v.size),bitwise_equal=count==0)
   if np.issubdtype(v.dtype,np.floating):arrays[key]['max_absolute_difference']=float(np.max(np.abs(v.astype(np.float64)-ref_value.astype(np.float64))))
   if count and first_difference is None:
    index=int(np.flatnonzero(different)[0]);first_difference=dict(key=key,flat_index=index,native_stored_value=float(ref_value.flat[index]),jittor_stored_value=float(v.flat[index]))
assert dict(groups)=={'qweight':120,'qzeros':120,'scales':120,'g_idx':120},groups
files={}
for f in sorted(model.iterdir()):
 if not f.is_file():continue
 h=hashlib.sha256()
 with f.open('rb') as stream:
  for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
 files[f.name]=dict(bytes=f.stat().st_size,sha256=h.hexdigest())
assert files['modeling_internlm2.py']['sha256']=='6e7256f52877137d3f21407dc587ba5496f2521d9130e9a74e8c134c17c075bf'
report=dict(artifact_dir=str(model),status='candidate_original32768_export_verified_only_frozen500_pending',nodeid='tests/export/test_quant.py::test_reward_model',step=step,gpus=1,node=observer['slurm_node_name'],gpu='RTX 4090',original_arguments=args,terminal=terminal,quantized_group_counts=dict(groups),safetensors_keys=531,finite_float_values=float_values,files=files,observer=observer,scope='full original GPU export and four-array structure; no frozen500 L2 pass granted',verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(d/'candidate-original32768-four-array-sha256.json').write_text(json.dumps(dict(scope='frozen Native-vs-Jittor stored-array diagnostics only; bitwise differences are not a new acceptance threshold',native_export='251902.0',candidate_export=step,first_difference=first_difference,arrays=arrays),indent=2)+'\n')
out=d/'candidate-original32768-export-verification.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
