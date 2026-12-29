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
    from jittor_vllm import runtime,worker
    runtime._assert_frontend(jt,torch)
    assert issubclass(torch.Tensor,jt.Var) and 'libtorch_cuda' not in Path('/proc/self/maps').read_text()
    assert runtime.doctor(device='cuda')['preflight_ok']
    if '--offline' in sys.argv:runtime._install_adapter_patches()
    original_boot=worker.bootstrap
    def observe():
        original_boot()
        assert worker._STATE and jt.flags.use_cuda and jt.core.backend_fallback_count()==0
        (out/f'worker-{os.getpid()}.json').write_text(json.dumps(worker._STATE,default=str))
    worker.bootstrap=observe
else:
    assert 'jittor' not in sys.modules and torch.__version__=='2.13.0+cu130'
    assert Path(torch.__file__).resolve().is_relative_to(Path(os.environ['B_NATIVE_TORCH_ROOT']).resolve())
import requests
url='http://modelscope-open.oss-cn-hangzhou.aliyuncs.com/images/weather.wav'
payload=Path('weather-https.wav').read_bytes()
assert hashlib.sha256(payload).hexdigest()=='cb86b70e0c77767a97c7a6faebf520cd0ac73b948540a497560d5b2fbef3744c'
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
from vllm.model_executor.models.qwen2_audio import Qwen2AudioForConditionalGeneration
from vllm import envs
assert envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
model='Qwen/Qwen2-Audio-7B-Instruct'
test=Path(os.environ['S'])/'tests/test_align/test_vllm_vlm.py'
assert hashlib.sha256(test.read_bytes()).hexdigest()=='d4ec570b932924562b780308b126e366fad5340c9887d9cdfb49f0b85f72913f'
extra=dict(cpu_offload_gb=13.0,cpu_offload_params={'mlp.gate_up_proj','mlp.down_proj','self_attn.o_proj','self_attn.qkv_proj'})
if cand:
    extra.update(compilation_config=dict(mode=0),attention_config=dict(backend='TRITON_ATTN'),async_scheduling=False,worker_extension_cls='jittor_vllm.worker.RuntimeEvidenceExtension')
import scores
def offline():
    scores.probe()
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
    cfg=dict(model=model,gpu_memory_utilization=.6,max_model_len=8192,enforce_eager=True,limit_mm_per_prompt={'audio':2},**extra)
    inspect.signature(EngineArgs).bind(**cfg)
    a=SimpleNamespace(**cfg) if cand else EngineArgs(**cfg)
    assert set(a.cpu_offload_params)==extra["cpu_offload_params"] and a.cpu_offload_gb==13 and a.max_model_len==8192 and a.gpu_memory_utilization==.6
    p=AutoProcessor.from_pretrained(model,local_files_only=True)
    from swift.model import get_processor
    processor=get_processor(model_id_or_path=model,download_model=True)
    assert processor.feature_extractor.sampling_rate==16000
    x=load_audio(url,16000)
    import av
    from vllm.multimodal.audio import resample_audio_pyav
    import soundfile as sf
    waveform,hz=sf.read('weather-https.wav',dtype='float32')
    sampled=resample_audio_pyav(waveform.T,orig_sr=hz,target_sr=16000)
    assert np.isfinite(sampled).all() and sampled.size>0
    probe=resample_audio_pyav(x,orig_sr=16000,target_sr=8000)
    assert abs(probe.size-x.size//2)<=1 and np.isfinite(probe).all()
    print('PyAV',av.__version__,hz,sampled.shape,hashlib.sha256(sampled.tobytes()).hexdigest())
    f=p.feature_extractor(x,sampling_rate=16000,return_tensors='np').input_features
    assert np.isfinite(f).all()
    np.save(os.environ['SIDE']+'-features.npy',f)
    np.save(os.environ['SIDE']+'-audio.npy',x)
    print('PASS audio',x.shape,f.shape,torch.__version__,a.cpu_offload_gb)
if __name__=='__main__' and '--offline' in sys.argv:offline()

def bind(item):
    assert Path(item.path).resolve()==test.resolve() and item.name=='test_qwen2_audio'
    # The original file imports these globals only in its __main__ clause.
    item.module.InferRequest=InferRequest
    item.module.RequestConfig=RequestConfig
    def engine(name,**kw):
        assert name==model and kw==dict(max_model_len=8192,gpu_memory_utilization=.6,limit_mm_per_prompt={'audio':2},enforce_eager=True)
        v=VllmEngine(name,engine_kwargs=dict(extra),**kw)
        args=v.engine_args
        assert set(args.cpu_offload_params)==extra["cpu_offload_params"] and args.cpu_offload_gb==13.0 and args.gpu_memory_utilization==.6 and args.enforce_eager and args.max_model_len==8192
        (out/'engine.json').write_text(json.dumps(dict(dtype=str(args.dtype),model=name,offload=args.cpu_offload_gb,params=sorted(args.cpu_offload_params),**kw)))
        return v
    item.module.VllmEngine=engine

def run():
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
    import numpy as np
    tree=ast.parse(test.read_bytes())
    target='test_qwen2_audio'
    method='_infer_audio'
    helpers=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name==method]
    assert len(helpers)==1
    mod=SimpleNamespace()
    bind(SimpleNamespace(path=test,name=target,module=mod))
    scope=vars(mod)
    exec(compile(ast.Module(body=helpers,type_ignores=[]),str(test),'exec'),scope)
    response=scope[method](model)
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
