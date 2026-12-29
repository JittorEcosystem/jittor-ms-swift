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
    import positions
    original_boot=worker.bootstrap
    def observe():
        original_boot()
        assert worker._STATE and jt.flags.use_cuda and jt.core.backend_fallback_count()==0
        (out/f'worker-{os.getpid()}.json').write_text(json.dumps(worker._STATE,default=str))
    worker.bootstrap=observe
else:
    assert 'jittor' not in sys.modules and torch.__version__=='2.13.0+cu130'
    assert Path(torch.__file__).resolve().is_relative_to(Path(os.environ['B_NATIVE_TORCH_ROOT']).resolve())
import qwen_omni_utils
url='https://modelscope-open.oss-cn-hangzhou.aliyuncs.com/images/baby.mp4'
assert hashlib.sha256(Path('baby.mp4').read_bytes()).hexdigest()=='fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d'
orig_video=qwen_omni_utils.fetch_video
def cached_video(info,*a,**kw):
    assert info['video']==url
    x=orig_video(dict(info,video=str(Path('baby.mp4').resolve())),*a,**kw)
    print('offline video',x.shape,x.dtype,flush=True)
    return x
qwen_omni_utils.fetch_video=cached_video
from swift.infer_engine import InferRequest,RequestConfig,VllmEngine
from vllm.model_executor.offloader.uva import UVAOffloader
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.qwen2_5_omni_thinker import Qwen2_5OmniThinkerForConditionalGeneration
from vllm import envs
if cand:
    from vllm.model_executor.models import qwen2_5_omni_thinker as thinker
    # A partially implemented FA2 package cannot satisfy Transformers' imports.
    if thinker.flash_attn is not None and not callable(getattr(thinker.flash_attn, 'flash_attn_with_kvcache', None)):
        thinker.flash_attn = None
    assert thinker.flash_attn is None
    print('Omni audio tower: native vLLM optional FA2 unavailable branch',flush=True)

assert envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
model='Qwen/Qwen2.5-Omni-7B'
test=Path(os.environ['S'])/'tests/test_align/test_vllm_vlm.py'
assert hashlib.sha256(test.read_bytes()).hexdigest()=='d4ec570b932924562b780308b126e366fad5340c9887d9cdfb49f0b85f72913f'
extra=dict(cpu_offload_gb=9.0)
if cand:
    extra.update(compilation_config=dict(mode=0),attention_config=dict(backend='TRITON_ATTN'),async_scheduling=False,worker_extension_cls='jittor_vllm.worker.RuntimeEvidenceExtension')
import scores
import media
media.install()
if __name__=="__main__" and "--offline" in sys.argv:scores.probe()
def offline():
    if cand:import position_test
    import scalar_wire
    scalar_wire.install()
    scalar_wire.check()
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
    cfg=dict(model=model,gpu_memory_utilization=.6,max_model_len=8192,enforce_eager=True,limit_mm_per_prompt={'image':1,'video':1,'audio':1},**extra)
    inspect.signature(EngineArgs).bind(**cfg)
    a=SimpleNamespace(**cfg) if cand else EngineArgs(**cfg)
    assert a.cpu_offload_gb==9 and a.max_model_len==8192 and a.gpu_memory_utilization==.6
    from transformers import AutoConfig
    config=AutoConfig.from_pretrained(model,local_files_only=True).thinker_config.audio_config
    config.encoder_layers=1
    config.d_model=64
    config.encoder_attention_heads=2
    config.encoder_ffn_dim=128
    config.output_dim=64
    tower=thinker.Qwen2_5OmniAudioEncoder(config)
    assert tower.config._attn_implementation!='flash_attention_2'
    print('offline tower',tower.config._attn_implementation)
    p=AutoProcessor.from_pretrained(model,local_files_only=True)
    from swift.model import get_processor
    processor=get_processor(model_id_or_path=model,download_model=True)
    v=cached_video({'video':url})
    frame=v.float().numpy()
    np.save(os.environ["SIDE"]+"-video.npy",v.to(torch.uint8).numpy())
    assert np.isfinite(frame).all() and len(frame)>0
    print('PASS video',frame.shape,hashlib.sha256(frame.tobytes()).hexdigest(),torch.__version__,a.cpu_offload_gb)
if __name__=='__main__' and '--offline' in sys.argv:offline()

def bind(item):
    assert Path(item.path).resolve()==test.resolve() and item.name=='test_qwen2_5_omni'
    # The original file imports these globals only in its __main__ clause.
    item.module.InferRequest=InferRequest
    item.module.RequestConfig=RequestConfig
    def engine(name,**kw):
        assert name==model and kw==dict(max_model_len=8192,gpu_memory_utilization=.6,limit_mm_per_prompt={'image':1,'video':1,'audio':1},enforce_eager=True)
        v=VllmEngine(name,engine_kwargs=dict(extra),**kw)
        args=v.engine_args
        import scalar_wire
        scalar_wire.install()
        assert args.cpu_offload_gb==9.0 and args.gpu_memory_utilization==.6 and args.enforce_eager and args.max_model_len==8192
        (out/'engine.json').write_text(json.dumps(dict(dtype=str(args.dtype),model=name,offload=args.cpu_offload_gb,**kw)))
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
