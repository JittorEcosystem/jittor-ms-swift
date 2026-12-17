"""Compare every original Part CUDA isclose operand, including saved weights."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
NODE='tests/tuners/test_swift_base.py::TestSwift::test_part'
CASE='test_part'
SOURCE='c78fb259437ad0a6d1dcef35aa9b701aa3c60271'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(root,backend):
 rp=root/(CASE+'-official.json');tp=root/(CASE+'-placement.jsonl');d=json.loads(rp.read_text())
 assert d['exit_code']==0 and d['collected']==[NODE] and d['backend']==backend and d['device']=='cuda' and not d['collection_errors']
 assert d['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2' and d['upstream_source_sha256']==d['upstream_source_after_sha256']
 assert [(r['when'],r['outcome']) for r in d['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')] and not any(r['wasxfail'] for r in d['reports'])
 if backend=='jittor':
  assert d['fallback_before']==d['fallback_after']==0 and '/compat/shim/' in d['torch_file']
  identity=dict(x.split('=',1) for x in (root/'identity.txt').read_text().splitlines());assert identity['source_commit']==SOURCE
 else:assert '/site-packages/torch/' in d['torch_file'] and '/compat/' not in d['torch_file']
 rows=[json.loads(x) for x in tp.read_text().splitlines()];checks=[x for x in rows if x['kind']=='isclose'];assert len(checks)==11
 out=[]
 for i,x in enumerate(checks):
  assert x['node_id']==NODE and x['devices']==['cuda:0','cuda:0'] and x['left_dtype']==x['right_dtype']=='torch.float32'
  p=root/x['capture_file'];assert p.resolve().is_relative_to(root.resolve()) and sha(p)==x['capture_sha256']
  with np.load(p,allow_pickle=False) as z:
   assert set(z.files)=={'left','right'};arrays={k:z[k].copy() for k in ['left','right']}
  for k,a in arrays.items():
   assert a.dtype==np.float32 and list(a.shape)==x[k+'_shape'] and np.isfinite(a).all()
   if i==0:assert a.shape==(768,768) and np.all(a==1)
  out.append((x['line'],arrays))
 asset=root/('structbert-asset.jsonl' if backend=='torch' else 'asset-placement.jsonl')
 models=[x for x in map(json.loads,asset.read_text().splitlines()) if x['kind']=='model'];assert models and all(x['pinned_revision']=='561c9b4cb4926a6f65d9d50c27ae4d8da7e31912' for x in models)
 return out,{p.name:sha(p) for p in [rp,tp,asset]}
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists();n,nh=read(a.native,'torch');c,ch=read(a.candidate,'jittor');pairs=[]
 for i,((nl,nv),(cl,cv)) in enumerate(zip(n,c)):
  assert nl==cl
  for side in ['left','right']:
   ref,actual=nv[side],cv[side];assert ref.shape==actual.shape
   pairs.append(dict(index=i,original_line=nl,side=side,shape=list(ref.shape),passed=bool(np.allclose(actual,ref,rtol=1e-5,atol=1e-8)),max_abs_error=float(np.max(np.abs(actual-ref)))))
 out=dict(node_id=NODE,passed=all(x['passed'] for x in pairs),operand_pairs=pairs,independent_operand_pairs=22,rtol=1e-5,atol=1e-8,native_hashes=nh,candidate_hashes=ch,actual_candidate_source=SOURCE,initialization='pinned pretrained base; original explicit ones Part weight; no random adapter contributes to asserted forward outputs',whole_C_goal_complete=False)
 a.output.write_text(json.dumps(out,indent=2)+'\n');print(out['passed'],max(x['max_abs_error'] for x in pairs));return 0 if out['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
