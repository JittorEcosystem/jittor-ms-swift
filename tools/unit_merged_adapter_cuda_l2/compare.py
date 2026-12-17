"""Compare original CUDA outputs after exact native adapter-state replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CASES={
    'test_swift_lora_forward':('tests/tuners/test_merged_linear.py::TestMergedLinear::test_swift_lora_forward',4),
    'test_swift_adapter_forward':('tests/tuners/test_swift_base.py::TestSwift::test_swift_adapter_forward',3),
}


def read(directory,case,backend):
    node,count=CASES[case]
    rp=directory/(case+'-official.json');tp=directory/(case+'-placement.jsonl')
    r=json.loads(rp.read_text())
    assert r['backend']==backend and r['exit_code']==0 and r['collected']==[node] and not r['collection_errors']
    assert r['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
    assert [(v['when'],v['outcome']) for v in r['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')]
    assert not any(v.get('wasxfail') for v in r['reports'])
    if backend=='jittor':
        assert r['fallback_before']==r['fallback_after']==0 and '/compat/shim/' in r['torch_file']
    else:
        assert '/site-packages/torch/' in r['torch_file'] and '/compat/' not in r['torch_file']
    events=[json.loads(line) for line in tp.read_text().splitlines()]
    shared=[v for v in events if v['kind']=='shared_initialization'];assert len(shared)==1
    init=shared[0];assert init['parameter_count']==len(init['names'])>0
    assert init['algorithm_and_original_assertions_unchanged']
    checks=[v for v in events if v['kind']=='allclose'];assert len(checks)==count
    asset_path=directory/('structbert-asset.jsonl' if backend=='torch' else 'asset-placement.jsonl')
    assets=[json.loads(line) for line in asset_path.read_text().splitlines()]
    models=[v for v in assets if v['kind']=='model'];assert models
    assert all(v['pinned_revision']=='561c9b4cb4926a6f65d9d50c27ae4d8da7e31912' for v in models)
    snapshots={v['resolved_exact_snapshot'] for v in models};assert len(snapshots)==1
    if backend=='jittor':
        identity=dict(line.split('=',1) for line in (directory/'identity.txt').read_text().splitlines())
        assert identity['source_commit']=='1da1b1c5e1b572493fd71e52b61f7ff863c2e98a'
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [rp,tp,asset_path]}
    return init,checks,hashes,snapshots


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--native',type=Path,required=True);parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    assert not args.output.exists();records=[]
    for case,(node,_) in CASES.items():
        ns,na,nh,nasset=read(args.native,case,'torch');cs,ca,ch,casset=read(args.candidate,case,'jittor')
        assert nasset==casset
        assert ns['mode']=='capture' and cs['mode']=='replay'
        assert ns['names']==cs['names'] and ns['parameter_count']==cs['parameter_count']
        assert ns['artifact_sha256']==cs['artifact_sha256']
        artifact=args.native/'shared-initialization'/(case+'.safetensors')
        assert hashlib.sha256(artifact.read_bytes()).hexdigest()==ns['artifact_sha256']
        pairs=[]
        for index,(n,c) in enumerate(zip(na,ca)):
            assert n['line']==c['line'] and n['node_id']==c['node_id']==node
            assert n['devices']==c['devices']==['cuda:0','cuda:0']
            assert n['result']==c['result']
            for side in ('left','right'):
                assert n[side+'_dtype']==c[side+'_dtype']=='torch.float32'
                assert n[side+'_shape']==c[side+'_shape']
                native=np.asarray(n[side],dtype=np.float32);candidate=np.asarray(c[side],dtype=np.float32)
                assert list(native.shape)==list(candidate.shape)==n[side+'_shape']
                assert native.size and np.isfinite(native).all() and np.isfinite(candidate).all()
                delta=np.abs(candidate-native);passed=bool(np.all(delta<=1e-8+1e-5*np.abs(native)))
                pairs.append({'original_line':n['line'],'assertion_index':index,'operand':side,
                              'original_comparison_result':n['result'],
                              'shape':list(native.shape),'max_abs':float(delta.max()),'passed':passed})
        records.append({'nodeid':node,'shared_initialization_sha256':ns['artifact_sha256'],
                        'native_hashes':nh,'candidate_hashes':ch,'operands':pairs,
                        'passed':all(p['passed'] for p in pairs)})
    out={'rtol':1e-5,'atol':1e-8,'results':records,'passed':all(r['passed'] for r in records),
         'actual_candidate_source':'1da1b1c5e1b572493fd71e52b61f7ff863c2e98a',
         'asset_revision':'561c9b4cb4926a6f65d9d50c27ae4d8da7e31912',
         'scope':'original model/precision/algorithm/assertions; native trainable adapter initialization replay',
         'whole_C_goal_complete':False}
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print('NUMERIC_PASS',out['passed']);raise SystemExit(0 if out['passed'] else 1)


if __name__=='__main__':
    main()
