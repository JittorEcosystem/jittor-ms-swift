"""Compare both captured operands of all original CUDA LoRA reload checks."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
NODE='tests/tuners/test_peft.py::TestPeft::test_lora_reload_by_peft'
CASE='test_lora_reload_by_peft'
SOURCE='6a0d15056e354842027cdf617f125eced7772b645416d2032dec3f987e0d75f4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(root,backend):
 d=json.loads((root/(CASE+'-official.json')).read_text())
 assert d['exit_code']==0 and d['collected']==[NODE]
 assert d['backend']==backend and d['device']=='cuda' and d['probe_device'].startswith('cuda')
 if backend=='jittor':
  assert d['fallback_before']==d['fallback_after']==0 and '/compat/shim/' in d['torch_file']
  identity=dict(line.split('=',1) for line in (root/'identity.txt').read_text().splitlines())
  assert identity['source_commit']=='c78fb259437ad0a6d1dcef35aa9b701aa3c60271'
 else:
  assert '/site-packages/torch/' in d['torch_file'] and '/compat/' not in d['torch_file']
 assert d['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
 assert len(d['reports'])==3 and {r['when'] for r in d['reports']}=={'setup','call','teardown'}
 assert all(r['nodeid']==NODE and r['outcome']=='passed' and not r['wasxfail'] for r in d['reports'])
 assert not d['collection_errors']
 assert d['upstream_source_sha256']==d['upstream_source_after_sha256']
 records=[json.loads(x) for x in (root/(CASE+'-placement.jsonl')).read_text().splitlines()]
 shared=[x for x in records if x['kind']=='shared_initialization'];assert len(shared)==1
 shared=shared[0];assert shared['parameter_count']==72 and len(set(shared['names']))==72
 assert shared['original_source_sha256']==SOURCE and shared['node_id']==NODE
 comparisons=[x for x in records if x['kind']=='original_assertion_isclose']
 assert len(comparisons)==72 and len({x['key'] for x in comparisons})==72
 values={}
 for x in comparisons:
  assert x['node_id']==NODE and x['original_line']==118 and 'lora' in x['key']
  assert x['left_device'].startswith('cuda') and x['right_device'].startswith('cuda')
  p=root/x['capture_file'];assert p.resolve().is_relative_to(root.resolve()) and sha(p)==x['capture_sha256']
  with np.load(p,allow_pickle=False) as z:
   assert set(z.files)=={'left','right'}
   arrays={side:z[side].copy() for side in ['left','right']}
  for side,a in arrays.items():
   m=x[side];assert m['dtype']=='torch.float32' and a.dtype==np.float32
   assert list(a.shape)==m['shape'] and a.size==m['numel'] and a.dtype.str==m['numpy_dtype']
   assert m['finite'] and np.isfinite(a).all() and hashlib.sha256(a.tobytes(order='C')).hexdigest()==m['sha256']
  values[x['key']]=arrays
 return d,shared,values

def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 nd,ns,n=read(args.native,'torch');cd,cs,c=read(args.candidate,'jittor')
 assert ns['mode']=='capture' and cs['mode']=='replay' and ns['names']==cs['names'] and ns['artifact_sha256']==cs['artifact_sha256']
 assert sha(args.native/'shared-initialization'/(CASE+'.safetensors'))==ns['artifact_sha256']
 assert n.keys()==c.keys();results=[]
 for key in sorted(n):
  for side in ['left','right']:
   a,b=n[key][side],c[key][side];assert a.shape==b.shape and a.dtype==b.dtype
   ok=bool(np.allclose(b,a,rtol=1e-5,atol=1e-8));error=float(np.max(np.abs(b-a)))
   results.append(dict(key=key,operand=side,shape=list(a.shape),max_abs_error=error,passed=ok))
 result=dict(node_id=NODE,passed=all(x['passed'] for x in results),original_comparisons=72,independent_operand_pairs=144,rtol=1e-5,atol=1e-8,shared_initialization_sha256=ns['artifact_sha256'],native_torch_file=nd['torch_file'],candidate_torch_file=cd['torch_file'],max_abs_error=max(x['max_abs_error'] for x in results),comparisons=results)
 result.update(actual_candidate_source='c78fb259437ad0a6d1dcef35aa9b701aa3c60271',whole_C_goal_complete=False,
               evidence_hashes={backend:{name:sha(root/name) for name in [CASE+'-official.json',CASE+'-placement.jsonl']} for backend,root in [('native',args.native),('candidate',args.candidate)]})
 assert not args.output.exists()
 args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='comparisons'}));return 0 if result['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
