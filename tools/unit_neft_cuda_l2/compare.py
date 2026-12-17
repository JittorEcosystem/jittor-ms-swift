"""Verify NEFT CUDA controls and every independent original operand pair."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

COUNTS={'test_neft':(2,398,1),'test_neft_lora':(5,72,2)}
SOURCE='c78fb259437ad0a6d1dcef35aa9b701aa3c60271'
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def load(root,case,backend):
    report=root/(case+'-official.json');trace=root/(case+'-placement.jsonl')
    d=json.loads(report.read_text());node='tests/tuners/test_neft.py::TestNEFT::'+case
    assert d['exit_code']==0 and d['backend']==backend and d['device']=='cuda'
    assert d['collected']==[node] and not d['collection_errors']
    assert d['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
    assert d['upstream_source_sha256']==d['upstream_source_after_sha256']
    assert [(r['when'],r['outcome']) for r in d['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')]
    assert not any(r['wasxfail'] for r in d['reports'])
    if backend=='jittor':
        assert '/compat/shim/' in d['torch_file'] and d['fallback_before']==d['fallback_after']==0
        identity=dict(x.split('=',1) for x in (root/'identity.txt').read_text().splitlines())
        assert identity['source_commit']==SOURCE and identity['allocated_gpu']=='1'
    else:assert '/site-packages/torch/' in d['torch_file'] and '/compat/' not in d['torch_file']
    rows=[json.loads(x) for x in trace.read_text().splitlines()]
    a,b,noise=COUNTS[case]
    assert sum(r['kind']=='allclose' for r in rows)==a
    assert sum(r['kind']=='isclose' for r in rows)==b
    assert sum(r['kind']=='shared_noise' for r in rows)==noise
    assert [r for r in rows if r['kind']=='capture_complete']==[dict(kind='capture_complete',comparison_count=a+b,noise_count=noise)]
    checks=[r for r in rows if r['kind'] in ('allclose','isclose')]
    assert [r['index'] for r in checks]==list(range(1,a+b+1))
    assert all(r['devices']==['cuda:0','cuda:0'] for r in checks)
    return rows,checks,{report.name:sha(report),trace.name:sha(trace)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--case',choices=COUNTS,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();assert not args.output.exists()
    nr,n,nh=load(args.native,args.case,'torch');cr,c,ch=load(args.candidate,args.case,'jittor')
    for kind in ['base_full_state','neft_source']:
        assert [r for r in nr if r['kind']==kind]==[r for r in cr if r['kind']==kind],kind
    for kind in ['shared_noise','shared_adapter']:
        ref=[r for r in nr if r['kind']==kind];got=[r for r in cr if r['kind']==kind]
        assert len(ref)==len(got)
        for left,right in zip(ref,got):
            assert left['mode']=='capture' and right['mode']=='replay'
            if kind=='shared_noise':
                np.testing.assert_allclose(right['bounds'],left['bounds'],rtol=1e-7,atol=0)
                control=args.native/'shared-initialization'/(args.case+'-noise-'+str(left['index'])+'.npz')
                omit={'mode','bounds'}
            else:
                control=args.native/'shared-initialization'/(args.case+'-adapter.safetensors')
                omit={'mode'}
            assert sha(control)==left['artifact_sha256']
            assert {k:v for k,v in left.items() if k not in omit}=={k:v for k,v in right.items() if k not in omit}
    pairs=[]
    for ref,got in zip(n,c):
        assert all(ref[k]==got[k] for k in ['kind','line','index','devices'])
        if ref['kind']=='allclose':assert ref['result']==got['result']
        for side in ['left','right']:
            a,b=ref[side],got[side]
            assert all(a[k]==b[k] for k in ['shape','dtype','numpy_dtype','numel','finite']) and a['finite']
            row=dict(comparison_index=ref['index'],original_line=ref['line'],kind=ref['kind'],side=side,shape=a['shape'],dtype=a['dtype'])
            if ref['kind']=='allclose':
                x=np.load(args.native/a['file'],allow_pickle=False);y=np.load(args.candidate/b['file'],allow_pickle=False)
                assert x.shape==y.shape==tuple(a['shape']) and x.dtype.str==y.dtype.str==a['numpy_dtype']
                assert hashlib.sha256(x.tobytes()).hexdigest()==a['sha256']
                assert hashlib.sha256(y.tobytes()).hexdigest()==b['sha256']
                assert np.isfinite(x).all() and np.isfinite(y).all()
                row.update(passed=bool(np.allclose(y,x,rtol=1e-5,atol=1e-8)),max_abs_difference=float(np.max(np.abs(y.astype(np.float64)-x.astype(np.float64)))),criterion='rtol1e-5/atol1e-8;native reference;complete raw operand')
            else:row.update(passed=a['sha256']==b['sha256'],native_value_sha256=a['sha256'],candidate_value_sha256=b['sha256'],criterion='full actual dtype value bytes equality;stronger than isclose')
            pairs.append(row)
    result=dict(node_id='tests/tuners/test_neft.py::TestNEFT::'+args.case,passed=all(r['passed'] for r in pairs),independent_operand_pairs=len(pairs),controls='exact asset base full-state hashes;genuine native NEFT noise replay;native LoRA initialization replay',rtol=1e-5,atol=1e-8,comparisons=pairs,native_hashes=nh,candidate_hashes=ch,actual_candidate_source=SOURCE,whole_C_goal_complete=False)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(result['passed'],len(pairs));return 0 if result['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
