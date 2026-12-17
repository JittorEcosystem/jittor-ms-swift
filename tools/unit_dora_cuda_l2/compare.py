"""Original DoRA conversion parity; derived magnitude state is never replayed."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
NODE='tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_ok'
CASE='test_save_to_peft_ok'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(root,backend):
 p=root/(CASE+'-official.json');report=json.loads(p.read_text())
 assert report['backend']==backend and report['device']=='cuda' and report['exit_code']==0 and report['collected']==[NODE] and not report['collection_errors']
 assert report['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2' and report['upstream_source_sha256']==report['upstream_source_after_sha256']
 assert [(r['when'],r['outcome']) for r in report['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')] and not any(r['wasxfail'] for r in report['reports'])
 if backend=='jittor':assert report['fallback_before']==report['fallback_after']==0 and '/compat/shim/' in report['torch_file']
 else:assert '/site-packages/torch/' in report['torch_file'] and '/compat/' not in report['torch_file']
 trace=root/(CASE+'-placement.jsonl');rows=[json.loads(x) for x in trace.read_text().splitlines()]
 derived=[r for r in rows if r['kind']=='dora_derived_initialization'];assert derived==[dict(kind='dora_derived_initialization',magnitude_tensors=72,magnitude_replayed=False,base_control_precedes_prepare=True,lora_B_all_zero=True)]
 assert [r for r in rows if r['kind']=='capture_complete']==[dict(kind='capture_complete',comparisons=432,magnitudes_replayed=False)]
 controls={r['scope']:r for r in rows if r['kind']=='shared_initialization'};assert set(controls)=={'base','adapter'} and controls['base']['tensor_count']==202 and controls['adapter']['tensor_count']==144
 assert not any('magnitude' in name for name in controls['adapter']['names'])
 checks=[r for r in rows if r['kind']=='original_assertion_isclose'];assert len(checks)==432
 for r in checks:assert r['node_id']==NODE and r['left_device']==r['right_device']=='cuda:0'
 return controls,checks,{p.name:sha(p),trace.name:sha(trace)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
 n,nchecks,nh=load(a.native,'torch');c,cchecks,ch=load(a.candidate,'jittor')
 stage_path=a.candidate/'native-control-stage.json'
 stage=json.loads(stage_path.read_text()) if stage_path.exists() else None
 for scope in ['base','adapter']:
  assert n[scope]['mode']=='capture' and c[scope]['mode']=='replay' and n[scope]['names']==c[scope]['names'] and n[scope]['artifact_sha256']==c[scope]['artifact_sha256']
  control=a.native/'shared-initialization'/(CASE+'-'+scope+'.safetensors')
  if control.exists():assert sha(control)==n[scope]['artifact_sha256']
  else:
   assert stage is not None
   assert stage['files']['shared-initialization/'+CASE+'-'+scope+'.safetensors']['sha256']==n[scope]['artifact_sha256']
 pairs=[]
 for nr,cr in zip(nchecks,cchecks):
  assert all(nr[k]==cr[k] for k in ['key','original_line'])
  for side in ['left','right']:
   x,y=nr[side],cr[side];assert all(x[k]==y[k] for k in ['shape','dtype','numpy_dtype','numel','finite']) and x['finite']
   ref=np.load(a.native/x['file'],allow_pickle=False);got=np.load(a.candidate/y['file'],allow_pickle=False)
   assert hashlib.sha256(ref.tobytes()).hexdigest()==x['sha256'] and hashlib.sha256(got.tobytes()).hexdigest()==y['sha256']
   assert ref.shape==got.shape==tuple(x['shape']) and np.isfinite(ref).all() and np.isfinite(got).all()
   ok=bool(np.allclose(got,ref,rtol=1e-5,atol=1e-8))
   pairs.append(dict(key=nr['key'],line=nr['original_line'],side=side,shape=x['shape'],dtype=x['dtype'],passed=ok,bitwise_equal=x['sha256']==y['sha256'],max_abs=float(np.max(np.abs(got.astype('float64')-ref.astype('float64'))))))
 out=dict(node_id=NODE,passed=all(r['passed'] for r in pairs),independent_operand_pairs=len(pairs),rtol=1e-5,atol=1e-8,controls='native random first base202 and LoRAA/B144 only;72derivedmagnitudes computed independently,not replayed',pairs=pairs,native_hashes=nh,candidate_hashes=ch,whole_C_goal_complete=False)
 a.output.write_text(json.dumps(out,indent=2)+'\n');print(out['passed'],len(pairs));return 0 if out['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
