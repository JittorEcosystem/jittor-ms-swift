import os,sys,hashlib,json,socket
from pathlib import Path
def audit(event,args):
    if event=='socket.connect' and isinstance(args[1],tuple) and args[1][0] not in ('localhost','127.0.0.1','::1',socket.gethostname()):
        raise RuntimeError('offline')
sys.addaudithook(audit)
import torch
from torch.func import functional_call
cand=os.environ['SIDE']=='candidate'
out=Path(os.environ['OUT'])
if cand:
    import jittor as jt
    # Only used in the return_tensors annotation of the pinned tokenizer.
    from transformers.utils import TensorType
    if not hasattr(torch,"TensorType"): torch.TensorType=TensorType
    from jittor_vllm import runtime,worker
    runtime._assert_frontend(jt,torch)
    assert issubclass(torch.Tensor,jt.Var) and 'libtorch_cuda' not in Path('/proc/self/maps').read_text()
    assert runtime.doctor(device='cuda')['preflight_ok']
    if '--offline' in sys.argv:runtime._install_adapter_patches()
    original_boot=worker.bootstrap
    def observe():
        original_boot()
        import kv_boundary
        kv_boundary.install()
        assert worker._STATE and jt.flags.use_cuda and jt.core.backend_fallback_count()==0
        (out/f'worker-{os.getpid()}.json').write_text(json.dumps(worker._STATE,default=str))
    worker.bootstrap=observe
else:
    assert 'jittor' not in sys.modules and torch.__version__=='2.13.0+cu130'
    assert Path(torch.__file__).resolve().is_relative_to(Path(os.environ['B_NATIVE_TORCH_ROOT']).resolve())
import requests
url='http://modelscope-open.oss-cn-hangzhou.aliyuncs.com/images/cat.png'
payload=Path('cat.png').read_bytes()
assert hashlib.sha256(payload).hexdigest()=='c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da'
def local(self,method,uri,*a,**kw):
    if uri!=url or method.upper()!='GET':raise RuntimeError('offline source '+str(uri))
    r=requests.Response()
    r.url=uri
    r.status_code=200
    r._content=payload
    return r
requests.Session.request=local

from swift.infer_engine import InferRequest,RequestConfig,VllmEngine
from vllm.model_executor.offloader.uva import UVAOffloader
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.glm4v import GLM4VForCausalLM, GLM4VImageProcessorFast
from vllm import envs
assert envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
model='ZhipuAI/glm-4v-9b'
test=Path(os.environ['S'])/'tests/test_align/test_vllm_vlm.py'
assert hashlib.sha256(test.read_bytes()).hexdigest()=='d4ec570b932924562b780308b126e366fad5340c9887d9cdfb49f0b85f72913f'
extra=dict(cpu_offload_gb=16.0,cpu_offload_params={'mlp.dense_h_to_4h','mlp.dense_4h_to_h','self_attention.dense','self_attention.query_key_value'})
if cand:
    extra.update(num_gpu_blocks_override=512,block_size=16,compilation_config=dict(mode=0),attention_config=dict(backend='TRITON_ATTN'),async_scheduling=False,worker_extension_cls='jittor_vllm.worker.RuntimeEvidenceExtension')
import scores
import media
media.install()
if __name__=="__main__" and "--offline" in sys.argv:scores.probe()
def offline():
    if cand:import layout
    if cand:
        import kv_boundary
        kv_boundary.install()
        assert extra["num_gpu_blocks_override"]*extra["block_size"]==8192
    from swift.template.vision_utils import load_audio
    from transformers import AutoProcessor
    import numpy as np
    m=torch.nn.Linear(2,2,bias=False)
    with torch.no_grad():
        old=m.weight.detach().clone()
        x=torch.tensor([[1.,2.]])
        y=functional_call(m,{'weight':torch.eye(2)},args=(x,),kwargs={},tie_weights=False)
        assert torch.equal(y,x) and torch.equal(old,m.weight)
    import inspect
    from types import SimpleNamespace
    cfg=dict(model=model,gpu_memory_utilization=.6,max_model_len=4096,enforce_eager=True,limit_mm_per_prompt={'image':5,'video':0},**extra)
    inspect.signature(EngineArgs).bind(**cfg)
    a=SimpleNamespace(**cfg) if cand else EngineArgs(**cfg)
    assert set(a.cpu_offload_params)==extra["cpu_offload_params"] and a.cpu_offload_gb==16 and a.max_model_len==4096 and a.gpu_memory_utilization==.6
    from swift.model import get_processor
    from swift.template.vision_utils import load_image
    processor=get_processor(model_id_or_path=model,download_model=True)
    im=load_image(url)
    assert processor.tokenizer.encode("describe the image.")
    from swift.template import get_template
    tpl=get_template(processor)
    tpl.set_mode('vllm')
    ids=tpl.encode(InferRequest(messages=[dict(role='user',content='describe the image.')],images=[url]))['input_ids']
    assert len(ids)>0
    print('prompt ids',ids)
    chunks=GLM4VImageProcessorFast(size=dict(height=1120,width=1120)).preprocess([im],return_tensors='pt')
    data=chunks['pixel_values'].detach().float().numpy()
    assert np.isfinite(data).all()
    np.save(os.environ["SIDE"]+"-pixel.npy",data)
    print('pixel hash',data.shape,hashlib.sha256(data.tobytes()).hexdigest())
    print('PASS image',type(processor),im.size,torch.__version__,a.cpu_offload_gb)
if __name__=='__main__' and '--offline' in sys.argv:offline()

def bind(item):
    assert Path(item.path).resolve()==test.resolve() and item.name=='test_glm4v'
    # The original file imports these globals only in its __main__ clause.
    item.module.InferRequest=InferRequest
    item.module.RequestConfig=RequestConfig
    def engine(name,**kw):
        assert name==model and kw==dict(max_model_len=4096,gpu_memory_utilization=.6,limit_mm_per_prompt={'image':5,'video':0},enforce_eager=True)
        v=VllmEngine(name,engine_kwargs=dict(extra),**kw)
        args=v.engine_args
        assert args.num_gpu_blocks_override==512 and args.block_size==16
        assert set(args.cpu_offload_params)==extra["cpu_offload_params"] and args.cpu_offload_gb==16.0 and args.gpu_memory_utilization==.6 and args.enforce_eager and args.max_model_len==4096
        (out/'engine.json').write_text(json.dumps(dict(dtype=str(args.dtype),model=name,num_gpu_blocks_override=args.num_gpu_blocks_override,block_size=args.block_size,offload=args.cpu_offload_gb,params=sorted(args.cpu_offload_params),**kw)))
        infer=v.infer
        def observe_infer(*a,**kwargs):
            responses=infer(*a,**kwargs)
            result=responses[0].choices[0]
            text=result.message.content
            (out/'response.json').write_text(json.dumps(dict(content=text,finish=str(result.finish_reason),usage=str(responses[0].usage)),ensure_ascii=False))
            return responses
        v.infer=observe_infer
        return v
    item.module.VllmEngine=engine

def run():
    import numpy as np
    import ctypes,uuid
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    driver=ctypes.CDLL('libcuda.so.1')
    n=ctypes.c_int()
    uid=ctypes.create_string_buffer(16)
    assert driver.cuInit(0)==driver.cuDeviceGetCount(ctypes.byref(n))==0 and n.value==1
    assert driver.cuDeviceGetUuid(uid,0)==0
    actual='GPU-'+str(uuid.UUID(bytes=uid.raw))
    assert actual==os.environ['B_ALLOCATED_UUID']
    assert torch.cuda.device_count()==1
    (out/'identity.json').write_text(json.dumps(dict(uuid=actual,frontend=torch.__file__,version=torch.__version__,candidate=cand)))
    from types import SimpleNamespace
    import ast
    tree=ast.parse(test.read_bytes())
    target='test_glm4v' if model.startswith('ZhipuAI') else 'test_qwen2_5_omni'
    method='_infer_image' if target=='test_glm4v' else '_infer_video'
    helpers=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name==method]
    assert len(helpers)==1
    mod=SimpleNamespace()
    bind(SimpleNamespace(path=test,name=target,module=mod))
    scope=vars(mod)
    exec(compile(ast.Module(body=helpers,type_ignores=[]),str(test),'exec'),scope)
    if target=='test_glm4v':
        response=scope[method](model,max_model_len=4096)
    else:
        response=scope[method](model,limit_mm_per_prompt={'image':1,'video':1,'audio':1})
    assert isinstance(response,str) and response
    (out/'l2-response.json').write_text(json.dumps(response,ensure_ascii=False))
    rows=[json.loads(x) for x in (out/'tokens.jsonl').read_text().splitlines()]
    assert 0<len(rows)<=64 and len({r['pid'] for r in rows})==1
    for i,r in enumerate(rows):
        assert r['step']==i and r['digest']==hashlib.sha256(np.load(out/f'score-{i:02}.npy')).hexdigest()
    receipt={'l2_rows':len(rows),'node':target,'source':hashlib.sha256(test.read_bytes()).hexdigest()}
    if cand:
        receipt['fallback']=jt.core.backend_fallback_count()
        assert not receipt['fallback'] and 'libtorch_cuda' not in Path('/proc/self/maps').read_text()
    else:assert 'jittor' not in sys.modules
    (out/'l2-end.json').write_text(json.dumps(receipt))
    print('L2 captured',receipt)
    return 0
if __name__=='__main__' and '--offline' not in sys.argv:sys.exit(run())
