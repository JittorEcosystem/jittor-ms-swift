"""Require exact independent parity for every original adapter-state operand."""
import argparse,hashlib,json
from pathlib import Path
CASE='test_swift_multiple_adapters';NODE='tests/tuners/test_swift_base.py::TestSwift::'+CASE
SOURCE='c78fb259437ad0a6d1dcef35aa9b701aa3c60271'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(root,backend):
    report=root/(CASE+'-official.json');trace=root/(CASE+'-placement.jsonl');d=json.loads(report.read_text())
    assert d['exit_code']==0 and d['backend']==backend and d['device']=='cuda'
    assert d['collected']==[NODE] and not d['collection_errors']
    assert d['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2' and d['upstream_source_sha256']==d['upstream_source_after_sha256']
    assert [(r['when'],r['outcome']) for r in d['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')]
    assert not any(r['wasxfail'] for r in d['reports'])
    if backend=='jittor':
        assert '/compat/shim/' in d['torch_file'] and d['fallback_before']==d['fallback_after']==0
        identity=dict(x.split('=',1) for x in (root/'identity.txt').read_text().splitlines());assert identity['source_commit']==SOURCE and identity['allocated_gpu']=='1'
    else:assert '/site-packages/torch/' in d['torch_file'] and '/compat/' not in d['torch_file']
    rows=[json.loads(x) for x in trace.read_text().splitlines()];shared=[r for r in rows if r['kind']=='shared_initialization'];assert len(shared)==1;shared=shared[0]
    assert shared['tensor_count']==len(shared['names'])==len(set(shared['names']))==120
    checks=[r for r in rows if r['kind']=='isclose'];assert len(checks)==len({r['key'] for r in checks})==120
    assert [r for r in rows if r['kind']=='capture_complete']==[dict(kind='capture_complete',comparison_count=120)]
    for r in checks:
        assert r['devices']==['cuda:0','cuda:0'] and r['key'] in shared['names']
        for side in ['left','right']:assert r[side]['numel']>0 and len(r[side]['sha256'])==64
    return shared,{r['key']:r for r in checks},{report.name:sha(report),trace.name:sha(trace)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
    ns,n,nh=load(a.native,'torch');cs,c,ch=load(a.candidate,'jittor');assert ns['mode']=='capture' and cs['mode']=='replay'
    assert {k:v for k,v in ns.items() if k!='mode'}=={k:v for k,v in cs.items() if k!='mode'}
    assert sha(a.native/'shared-initialization'/(CASE+'.safetensors'))==ns['artifact_sha256']
    assert n.keys()==c.keys();pairs=[]
    for key in sorted(n):
        assert n[key]['line']==c[key]['line']
        for side in ['left','right']:
            ref,got=n[key][side],c[key][side];assert all(ref[k]==got[k] for k in ['shape','dtype','numpy_dtype','numel'])
            pairs.append(dict(key=key,original_line=n[key]['line'],side=side,shape=ref['shape'],dtype=ref['dtype'],passed=ref['sha256']==got['sha256'],native_value_sha256=ref['sha256'],candidate_value_sha256=got['sha256']))
    result=dict(node_id=NODE,passed=all(r['passed'] for r in pairs),independent_operand_pairs=240,criterion='all original120isclose operand pairs:complete actual-dtype value byte SHA256 equality;stronger than originalisclose',controls='native initialization of every original asserted LoRA/Adapter state;no base/forward operands in original;candidate writes live base_model parameters and verifies retained state',operand_pairs=pairs,native_hashes=nh,candidate_hashes=ch,actual_candidate_source=SOURCE,whole_C_goal_complete=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(result['passed'],len(pairs));return 0 if result['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
