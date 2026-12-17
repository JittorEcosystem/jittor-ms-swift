"""Compare all original ViT logits/state-sum operands under native controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
CASE='test_swift_restuning_vit'
NODE='tests/tuners/test_swift_restuning.py::TestSwiftResTuning::'+CASE
SOURCE='851c9577781153dc8fadbba104b98cdc11bec8dd'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(root,backend):
    report=root/(CASE+'-official.json');trace=root/(CASE+'-placement.jsonl');d=json.loads(report.read_text())
    assert d['exit_code']==0 and d['backend']==backend and d['device']=='cuda'
    assert d['collected']==[NODE] and not d['collection_errors']
    assert d['upstream_commit']=='ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
    assert d['upstream_source_sha256']==d['upstream_source_after_sha256']
    assert [(r['when'],r['outcome']) for r in d['reports']]==[('setup','passed'),('call','passed'),('teardown','passed')]
    assert not any(r['wasxfail'] for r in d['reports'])
    if backend=='jittor':
        assert '/compat/shim/' in d['torch_file'] and d['fallback_before']==d['fallback_after']==0
        identity=dict(x.split('=',1) for x in (root/'identity.txt').read_text().splitlines());assert identity['source_commit']==SOURCE and identity['allocated_gpu']=='1'
    else:assert '/site-packages/torch/' in d['torch_file'] and '/compat/' not in d['torch_file']
    rows=[json.loads(x) for x in trace.read_text().splitlines()]
    protocol=[r for r in rows if r['kind']=='approved_precision_protocol'];assert len(protocol)==1
    settings=protocol[0]['settings'];assert settings['matmul_tf32'] is False and settings['cudnn_tf32'] is False and settings['float32_matmul_precision']=='highest'
    controls=[r for r in rows if r['kind']=='shared_initialization'];assert len(controls)==2
    assert [r['index'] for r in controls]==[1,2]
    assert all(r['tensor_count']==96 and r['numel']==1198848 for r in controls)
    checks=[r for r in rows if r['kind']=='isclose'];assert len(checks)==2
    assert [r['index'] for r in checks]==[1,2]
    assert [r for r in rows if r['kind']=='capture_complete']==[dict(kind='capture_complete',comparison_count=2,prepare_count=2)]
    return rows,controls,checks,{report.name:sha(report),trace.name:sha(trace)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
    nr,ns,n,nh=load(a.native,'torch');cr,cs,c,ch=load(a.candidate,'jittor')
    for kind in ['base_full_state','forward_input']:
        ref=[r for r in nr if r['kind']==kind];got=[r for r in cr if r['kind']==kind]
        assert ref==got,kind
        assert len(ref)==(1 if kind=='base_full_state' else 3)
    for ref,got in zip(ns,cs):
        assert ref['mode']=='capture' and got['mode']=='replay'
        assert {k:v for k,v in ref.items() if k!='mode'}=={k:v for k,v in got.items() if k!='mode'}
        assert sha(a.native/'shared-initialization'/('vit-prepare-'+str(ref['index'])+'.safetensors'))==ref['artifact_sha256']
    pairs=[]
    for ref,got in zip(n,c):
        assert ref['line']==got['line'] and ref['index']==got['index']
        assert ref['devices']==got['devices']==['cuda:0','cuda:0']
        for side in ['left','right']:
            x,y=ref[side],got[side]
            assert all(x[k]==y[k] for k in ['shape','dtype','numpy_dtype','numel'])
            r=np.load(a.native/x['file'],allow_pickle=False);v=np.load(a.candidate/y['file'],allow_pickle=False)
            assert r.shape==v.shape==tuple(x['shape']) and r.dtype.str==v.dtype.str==x['numpy_dtype']
            assert np.isfinite(r).all() and np.isfinite(v).all()
            assert hashlib.sha256(r.tobytes()).hexdigest()==x['sha256'] and hashlib.sha256(v.tobytes()).hexdigest()==y['sha256']
            mask=np.isclose(v,r,rtol=1.3e-6,atol=1e-5)
            pairs.append(dict(index=ref['index'],original_line=ref['line'],side=side,shape=x['shape'],dtype=x['dtype'],passed=bool(mask.all()),failed_elements=int((~mask).sum()),max_abs_error=float(np.max(np.abs(v.astype(np.float64)-r.astype(np.float64)))),native_value_sha256=x['sha256'],candidate_value_sha256=y['sha256']))
    result=dict(node_id=NODE,passed=all(r['passed'] for r in pairs),independent_operand_pairs=4,rtol=1.3e-6,atol=1e-5,controls='exact fixed ViT base full-state hashes;original ones1x3x224x224 input;96 newly injected parameters for each originalResTuningvariant replayed from native;original seed calls preserved',operand_pairs=pairs,native_hashes=nh,candidate_hashes=ch,actual_candidate_source=SOURCE,whole_C_goal_complete=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(result['passed'],len(pairs));return 0 if result['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
