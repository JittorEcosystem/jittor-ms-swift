"""Audit retained CUDA logits from the original deterministic switching case."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

NODE = 'tests/tuners/test_swift_base.py::TestSwift::test_swift_multiple_adapters_switching'
NAME = 'test_swift_multiple_adapters_switching'
REVISION = '561c9b4cb4926a6f65d9d50c27ae4d8da7e31912'


def inspect(directory, backend, asset_file):
    rp=directory/(NAME+'-official.json');tp=directory/(NAME+'-placement.jsonl')
    report=json.loads(rp.read_text())
    assert report['exit_code']==0 and report['collected']==[NODE] and not report['collection_errors']
    assert report['backend']==backend and report['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
    assert [(r['when'],r['outcome']) for r in report['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')]
    assert not any(r.get('wasxfail') for r in report['reports'])
    if backend=='jittor':
        assert report['fallback_before']==report['fallback_after']==0
        assert '/compat/shim/' in report['torch_file']
    else:
        assert '/site-packages/torch/' in report['torch_file'] and '/compat/' not in report['torch_file']
    events=[json.loads(s) for s in tp.read_text().splitlines()]
    checks=[r for r in events if r['kind']=='allclose']
    assert [r['line'] for r in checks]==[475,482]
    for r in checks:
        assert r['node_id']==NODE and r['result'] and r['devices']==['cuda:0','cuda:0']
        assert r['left_dtype']==r['right_dtype']=='torch.float32'
        assert r['left_shape']==r['right_shape']==[1,2]
        for key in ('left','right'):
            value=np.asarray(r[key],dtype=np.float32)
            assert value.shape==(1,2) and np.isfinite(value).all()
    assets=[json.loads(s) for s in (directory/asset_file).read_text().splitlines()]
    models=[r for r in assets if r['kind']=='model']
    assert models and all(r['pinned_revision']==REVISION for r in models)
    snapshots={r['resolved_exact_snapshot'] for r in models};assert len(snapshots)==1
    return checks,snapshots,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [rp,tp,directory/asset_file]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('native',type=Path);parser.add_argument('candidate',type=Path)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=args.source.read_bytes()
    assert hashlib.sha256(source).hexdigest()=='e20bb41f2a8f9cf56229e4c6d6259a4ab2a4a87c1feb8e2ec6be5c6b01143a86'
    # Review anchors pin the original all-ones initialization, not a new seed fixture.
    tree=ast.parse(source.decode())
    owner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TestSwift')
    function=next(n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name==NAME)
    body=ast.get_source_segment(source.decode(),function)
    for anchor in ['nn.init.ones_(self.lora_A[adapter_name].weight)',
                   'nn.init.ones_(self.lora_B[adapter_name].weight)',
                   'nn.init.ones_(m.weight)', 'nn.init.ones_(m.bias)']:
        assert anchor in body
    native,ns,nh=inspect(args.native,'torch','structbert-asset.jsonl')
    candidate,cs,ch=inspect(args.candidate,'jittor','asset-placement.jsonl')
    assert ns==cs
    records=[]
    for a,b in zip(native,candidate):
        for side in ('left','right'):
            reference=np.asarray(a[side],dtype=np.float32)
            actual=np.asarray(b[side],dtype=np.float32)
            np.testing.assert_allclose(actual,reference,rtol=1e-5,atol=1e-8)
            records.append({'original_line':a['line'],'operand':side,'shape':[1,2],
                            'dtype':'float32','max_abs':float(np.max(np.abs(actual-reference))),
                            'native':a[side],'candidate':b[side]})
    result={'nodeid':NODE,'native_step':'247100.6','candidate_step':'248811.3',
            'upstream_commit':'ff5128777dd3dc5538f1a95fbcc29442c327d7d2',
            'actual_candidate_source':'0de4584ce2be7d824ab7494333fec8ecfdf5f335',
            'asset_revision':REVISION,'original_source_sha256':hashlib.sha256(source).hexdigest(),
            'initialization':'original explicitly initializes LoRA A/B and Adapter linear weights/biases to ones; exact pretrained snapshot reused',
            'rtol':1e-5,'atol':1e-8,'comparison':'independent retained original CUDA logits;4 operand pairs',
            'records':records,'native_hashes':nh,'candidate_hashes':ch,
            'gradient_applicability':'N/A original forward/switching assertions have no loss/backward/optimizer',
            'thread_scope':'default USE_UNIQUE_THREAD; optional0 branch not executed',
            'whole_C_goal_complete':False,'default_pin_acceptance':False}
    assert not args.output.exists();args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS',len(records),'independent operand pairs; max_abs',max(r['max_abs'] for r in records))


if __name__=='__main__':
    main()
