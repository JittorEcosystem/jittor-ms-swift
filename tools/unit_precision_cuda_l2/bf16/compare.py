"""Audit both retained original CUDA logits and adapter-state operands."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
CASES={'test_swift_lora_injection':'torch.float32','test_swift_lora_injection_bf16':'torch.bfloat16'}
SOURCE='851c9577781153dc8fadbba104b98cdc11bec8dd'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(root,case,backend):
 rp=root/(case+'-official.json');tp=root/(case+'-placement.jsonl');d=json.loads(rp.read_text());node='tests/tuners/test_swift_base.py::TestSwift::'+case
 assert d['exit_code']==0 and d['backend']==backend and d['collected']==[node] and not d['collection_errors']
 assert d['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2' and d['device']=='cuda'
 assert [(r['when'],r['outcome']) for r in d['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')]
 assert all(not r['wasxfail'] for r in d['reports']) and d['upstream_source_sha256']==d['upstream_source_after_sha256']
 if backend=='jittor':
  assert d['fallback_before']==d['fallback_after']==0 and '/compat/shim/' in d['torch_file']
  ident=dict(x.split('=',1) for x in (root/'identity.txt').read_text().splitlines());assert ident['source_commit']==SOURCE
  assert sha(root/'source-fix.patch')=='be59d2d2cb20c8fd368915afd9acca140cbe059842741ca633cff232623a0023'
 else:assert '/site-packages/torch/' in d['torch_file'] and '/compat/' not in d['torch_file']
 rows=[json.loads(x) for x in tp.read_text().splitlines()]
 protocol=[x for x in rows if x['kind']=='approved_precision_protocol'];assert len(protocol)==1
 settings=protocol[0]['settings'];assert settings['matmul_tf32'] is False and settings['cudnn_tf32'] is False and settings['float32_matmul_precision']=='highest'
 assert protocol[0]['official_assertions_unchanged'] and protocol[0]['extra_L2_tolerances']=={'float32':{'rtol':1.3e-6,'atol':1e-5},'bfloat16':{'rtol':0.016,'atol':1e-5}}
 if case.endswith('_bf16'):assert settings['bf16_reduction']=='False'
 if backend=='torch' and case.endswith('_bf16'):assert 'cublaslt' in settings['preferred_blas'].lower() and settings['bf16_reduction']=='False'
 shared=[x for x in rows if x['kind']=='shared_initialization'];assert len(shared)==1
 shared=shared[0];assert shared['parameter_count']==72 and len(set(shared['names']))==72
 values={};checks=[x for x in rows if x['kind'] in ['isclose','allclose']]
 assert len([x for x in checks if x['kind']=='allclose'])==1
 assert len([x for x in checks if x['kind']=='isclose'])==72
 for x in checks:
  assert x['node_id']==node and x['devices']==['cuda:0','cuda:0']
  assert x['left_dtype']==x['right_dtype']
  if x['kind']=='allclose':
   assert x['line']==172 and x['result'] and x['left_dtype']==CASES[case]
   arrays={k:np.asarray(x[k],dtype=np.float32) for k in ['left','right']};key='logits'
  else:
   assert x['line']==178 and 'lora' in x['key'];key=x['key']
   p=root/x['capture_file'];assert p.resolve().is_relative_to(root.resolve()) and sha(p)==x['capture_sha256']
   with np.load(p,allow_pickle=False) as z:
    assert set(z.files)=={'left','right'};arrays={k:z[k].copy() for k in ['left','right']}
  assert key not in values
  for k,a in arrays.items():assert list(a.shape)==x[k+'_shape'] and a.size and np.isfinite(a).all()
  values[key]=(arrays,x['left_dtype'])
 asset=root/('structbert-asset.jsonl' if backend=='torch' else 'asset-placement.jsonl')
 models=[x for x in map(json.loads,asset.read_text().splitlines()) if x['kind']=='model'];assert models and all(x['pinned_revision']=='561c9b4cb4926a6f65d9d50c27ae4d8da7e31912' for x in models)
 return shared,values,{p.name:sha(p) for p in [rp,tp,asset]}
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--case',choices=sorted(CASES));a=p.parse_args();assert not a.output.exists();results=[]
 for case in ([a.case] if a.case else list(CASES)):
  ns,n,nh=load(a.native,case,'torch');cs,c,ch=load(a.candidate,case,'jittor')
  assert ns['mode']=='capture' and cs['mode']=='replay' and ns['names']==cs['names'] and ns['artifact_sha256']==cs['artifact_sha256']
  assert sha(a.native/'shared-initialization'/(case+'.safetensors'))==ns['artifact_sha256'] and n.keys()==c.keys()
  pairs=[]
  for key in sorted(n):
   nv,nd=n[key];cv,cd=c[key];assert nd==cd
   for side in ['left','right']:
    ref,actual=nv[side],cv[side];assert ref.shape==actual.shape
    rtol=0.016 if nd=='torch.bfloat16' else 1.3e-6;atol=1e-5
    pairs.append(dict(key=key,side=side,original_dtype=nd,rtol=rtol,atol=atol,passed=bool(np.allclose(actual,ref,rtol=rtol,atol=atol)),max_abs_error=float(np.max(np.abs(actual.astype(np.float64)-ref.astype(np.float64))))))
  results.append(dict(case=case,passed=all(x['passed'] for x in pairs),operand_pairs=pairs,native_hashes=nh,candidate_hashes=ch,shared_initialization_sha256=ns['artifact_sha256']))
 out=dict(passed=all(x['passed'] for x in results),results=results,dtype_tolerances={'float32':{'rtol':1.3e-6,'atol':1e-5},'bfloat16':{'rtol':0.016,'atol':1e-5}},user_approved_protocol=True,old_failures_retained=True,actual_candidate_source=SOURCE,source_patch_sha256='be59d2d2cb20c8fd368915afd9acca140cbe059842741ca633cff232623a0023',optional_unique_thread_merge_branch='not executed;default profile',whole_C_goal_complete=False)
 a.output.write_text(json.dumps(out,indent=2)+'\n');print([(x['case'],x['passed'],max(y['max_abs_error'] for y in x['operand_pairs'])) for x in results]);return 0 if out['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
