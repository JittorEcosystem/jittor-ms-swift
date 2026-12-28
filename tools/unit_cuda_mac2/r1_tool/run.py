import offline, os, sys, functools, json, time, hashlib
from pathlib import Path
from types import MethodType
import numpy as np
import pytest, torch, swift, transformers
node='tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill'
out=Path(os.environ['OUT'])
src=Path(os.environ['SRC'])
candidate=os.environ['SIDE']=='candidate'
assert Path(swift.__file__).resolve().parent==src/'swift'
assert hashlib.sha256((src/node.split('::')[0]).read_bytes()).hexdigest()=='097fbe19ce177121a67e5d83f2ccae2ad73e118a5465b93ab758a058a5f7c78f'
receipt=dict(node=node,torch=torch.__file__,transformers=transformers.__version__,calls=[])
def check():
    assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name(0)
    receipt['device']=torch.cuda.get_device_name(0)
    if candidate:
        import jittor as jt
        assert issubclass(torch.Tensor,jt.Var) and jt.flags.use_cuda and 'libtorch_cuda.so' not in Path('/proc/self/maps').read_text()
        receipt['fallback']=jt.core.backend_fallback_count()
        assert not receipt['fallback']
    else:
        assert 'jittor' not in sys.modules
    (out/'receipt.json').write_text(json.dumps(receipt))

def tensor(t):
    arr=t.detach().float().cpu().numpy()
    return [str(t.dtype).split('.')[-1],list(arr.shape),hashlib.sha256(arr.tobytes()).hexdigest()]

def nested(x):
    if isinstance(x,(tuple,list)):return [nested(v) for v in x]
    return tensor(x)

def state(model):
    table={}
    for group,items in [('parameter',model.named_parameters()),('buffer',model.named_buffers())]:
        for key,x in items:
            if group=='parameter':assert x.is_cuda,key
            h=hashlib.sha256()
            flat=x.detach().reshape(-1)
            for i in range(0,flat.numel(),1<<21):
                arr=flat[i:i+(1<<21)].float().cpu().numpy()
                assert np.isfinite(arr).all(),(group,key,i)
                h.update(arr.tobytes())
            table[group+':'+key]=[str(x.dtype).split('.')[-1],list(x.shape),h.hexdigest()]
    assert table
    (out/'state.json').write_text(json.dumps(table,sort_keys=True))
    print('loaded',len(table),flush=True)

def pytest_collection_modifyitems(items):
    assert len(items)==1 and items[0].nodeid==node
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0,1,2,3'
    os.environ['CUDA_VISIBLE_DEVICES']='0'

def pytest_runtest_setup(item):
    assert item.nodeid==node
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    check()
    offline.install()
    from swift.infer_engine import TransformersEngine,RequestConfig
    from swift.utils import get_logger,seed_everything
    item.module.TransformersEngine=TransformersEngine
    from swift.infer_engine import InferRequest
    item.module.InferRequest=InferRequest
    item.module.RequestConfig=RequestConfig
    item.module.logger=get_logger()
    item.module.seed_everything=seed_everything
    original=TransformersEngine.infer
    @functools.wraps(original)
    def observe(self,*a,**kw):
        model=self.model
        k=len(receipt['calls'])
        assert k==0 and kw['request_config'].max_tokens==512 and kw['request_config'].temperature==0
        assert a[0][0].tools and a[0][0].messages[-1]['role']=='tool'
        from adapter import configure
        configure(self.template)
        state(model)
        rows=[]
        prefixes=[]
        calls=[]
        f=model.forward
        g=model.generate
        @functools.wraps(f.__func__)
        def forward(m,*args,**kwargs):
            step_input={name:tensor(kwargs[name]) for name in ('input_ids','position_ids','attention_mask','inputs_embeds','cache_position') if hasattr(kwargs.get(name),'detach')}
            if args and hasattr(args[0],'detach'):step_input['positional']=tensor(args[0])
            prefixes.append(step_input)
            result=f(*args,**kwargs)
            logits=result.logits
            assert logits.is_cuda and logits.shape[0]==1
            z=logits[0,-1,:].detach().float().cpu().numpy().copy()
            assert np.isfinite(z).all()
            rows.append(z)
            return result
        @functools.wraps(g.__func__)
        def generate(m,*args,**kwargs):
            inputs={name:tensor(x) for name,x in kwargs.items() if hasattr(x,'detach')}
            if args and hasattr(args[0],'detach'):inputs['positional']=tensor(args[0])
            ids=kwargs.get('input_ids',kwargs.get('inputs',args[0] if args else None))
            assert ids is not None and ids.is_cuda and ids[0].detach().cpu().numpy().tolist()==json.loads((Path(os.environ['BASE'])/'native.ids').read_text())
            assert inputs
            result=g(*args,**kwargs)
            seq=getattr(result,'sequences',result)
            calls.append((inputs,seq[0].detach().cpu().numpy().copy()))
            return result
        start=time.monotonic()
        model.forward,model.generate=MethodType(forward,model),MethodType(generate,model)
        try:response=original(self,*a,**kw)
        finally:model.forward,model.generate=f,g
        (inputs,seq),=calls
        assert 0<len(rows)<=512 and len(seq)>=len(rows)
        data=np.stack(rows)
        np.save(out/f'logits-{k}.npy',data,allow_pickle=False)
        receipt['calls'].append(dict(inputs=inputs,prefixes=prefixes,shape=list(data.shape),tokens=seq[-len(rows):].tolist(),
            text=response[0].choices[0].message.content,sha=hashlib.sha256(data.tobytes()).hexdigest(),seconds=time.monotonic()-start))
        check()
        return response
    TransformersEngine.infer=observe

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert torch.cuda.current_device()==0 and torch.cuda.device_count()==1
    check()
    rc=pytest.main(['-q','-s','-p','no:cacheprovider','--rootdir',str(src),'--junitxml',str(out/'junit.xml'),str(src/node)],plugins=[sys.modules[__name__]])
    check()
    if rc:sys.exit(rc)
    assert len(receipt['calls'])==1 and receipt['calls'][0]['text'].strip()
