"""Require bitwise value equality for every original full-state GPU comparison."""
import argparse,hashlib,json
from pathlib import Path
CASES={'test_peft_lora_injection':(72,274),'test_peft_adalora_injection':(144,346),'test_peft_lora_dtype':(72,274)}
SOURCE='851c9577781153dc8fadbba104b98cdc11bec8dd'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(root,case,backend):
 node='tests/tuners/test_peft.py::TestPeft::'+case;rp=root/(case+'-official.json');tp=root/(case+'-placement.jsonl');d=json.loads(rp.read_text())
 assert d['exit_code']==0 and d['backend']==backend and d['collected']==[node] and d['device']=='cuda' and not d['collection_errors']
 assert d['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2' and d['upstream_source_sha256']==d['upstream_source_after_sha256']
 assert [(r['when'],r['outcome']) for r in d['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')] and not any(r['wasxfail'] for r in d['reports'])
 if backend=='jittor':
  assert d['fallback_before']==d['fallback_after']==0 and '/compat/shim/' in d['torch_file']
  identity=dict(x.split('=',1) for x in (root/'identity.txt').read_text().splitlines());assert identity['source_commit']==SOURCE
 else:assert '/site-packages/torch/' in d['torch_file'] and '/compat/' not in d['torch_file']
 rows=[json.loads(x) for x in tp.read_text().splitlines()];shared=[x for x in rows if x['kind']=='shared_initialization'];assert len(shared)==2
 s={x['scope']:x for x in shared};assert set(s)=={'base','adapter'}
 assert s['base']['tensor_count']==len(set(s['base']['names']))==202
 assert s['adapter']['tensor_count']==len(set(s['adapter']['names']))==CASES[case][0]
 checks=[x for x in rows if x['kind']=='original_assertion_isclose'];assert len(checks)==len({x['key'] for x in checks})==CASES[case][1]
 for x in checks:
  assert x['node_id']==node and x['left_device']==x['right_device']=='cuda:0'
  for side in ['left','right']:
   q=x[side];assert q['finite'] and q['numel']>0 and len(q['sha256'])==64
 return s,{x['key']:x for x in checks},{p.name:sha(p) for p in [rp,tp]}
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--case',choices=CASES,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists();ns,n,nh=load(a.native,a.case,'torch');cs,c,ch=load(a.candidate,a.case,'jittor')
 for scope in ['base','adapter']:
  assert ns[scope]['mode']=='capture' and cs[scope]['mode']=='replay'
  assert ns[scope]['names']==cs[scope]['names'] and ns[scope]['artifact_sha256']==cs[scope]['artifact_sha256']
  assert sha(a.native/'shared-initialization'/(a.case+'-'+scope+'.safetensors'))==ns[scope]['artifact_sha256']
 assert n.keys()==c.keys();pairs=[]
 for key in sorted(n):
  assert n[key]['original_line']==c[key]['original_line']
  for side in ['left','right']:
   ref,actual=n[key][side],c[key][side]
   assert all(ref[k]==actual[k] for k in ['shape','dtype','numpy_dtype','numel'])
   pairs.append(dict(key=key,side=side,shape=ref['shape'],dtype=ref['dtype'],native_value_sha256=ref['sha256'],candidate_value_sha256=actual['sha256'],passed=ref['sha256']==actual['sha256']))
 out=dict(node_id='tests/tuners/test_peft.py::TestPeft::'+a.case,passed=all(x['passed'] for x in pairs),independent_operand_pairs=len(pairs),criterion='complete actual-dtype contiguous value bytes SHA256 equality; stronger than original allclose; no truncated operands',comparisons=pairs,native_hashes=nh,candidate_hashes=ch,actual_candidate_source=SOURCE,whole_C_goal_complete=False)
 a.output.write_text(json.dumps(out,indent=2)+'\n');print(out['passed'],len(pairs));return 0 if out['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
