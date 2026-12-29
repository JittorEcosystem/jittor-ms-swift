import os,json,sys,hashlib
from pathlib import Path
import numpy as np
from vllm.v1.worker.gpu import model_runner as runner
from vllm.v1.worker.gpu.sample import sampler
import torch

root=Path(os.environ['OUT'])
assert hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest()=='d7bae5b05a2a9f02c1ba29f0b4b32434cee43c3b369d3985505d3f8ed89b461b'
assert hashlib.sha256(Path(sampler.__file__).read_bytes()).hexdigest()=='408b08c4ac66de271f476460490f360ef2a9b73528a346d132a22326e1674369'
assert runner.Sampler is sampler.Sampler
original=sampler.Sampler.__call__
real_sample=runner.GPUModelRunner.sample.__code__
def snapshot(x):
    return x.detach().float().cpu().numpy().copy()
def capturing():
    # The driver writes this only after VllmEngine returns from initialization.
    return (root/'engine.json').is_file()

def capture(self,logits,input_batch):
    if not capturing():
        return original(self,logits,input_batch)
    if sys._getframe(1).f_code is not real_sample:
        return original(self,logits,input_batch)
    assert input_batch.num_reqs==1 and input_batch.num_draft_tokens==0
    assert logits.ndim==2 and logits.shape[0]==1
    assert logits.is_cuda and logits.shape[1]>10000
    scores=snapshot(logits)
    result=original(self,logits,input_batch)
    emitted=int(result.num_sampled.item())
    assert emitted in (0,1)
    if not emitted:
        print('V2 dropped incomplete prefill',flush=True)
        return result
    token=int(result.sampled_token_ids.detach().cpu().numpy().item())
    assert 0<=token<scores.shape[1]
    prefix=root/'tokens.jsonl'
    number=len(prefix.read_text().splitlines()) if prefix.exists() else 0
    assert number<64
    with (root/f'score-{number:02}.npy').open('xb') as f:
        np.save(f,scores,allow_pickle=False)
    rec=dict(step=number,token=token,shape=list(scores.shape),dtype=str(logits.dtype),device=str(logits.device),pid=os.getpid(),digest=hashlib.sha256(scores).hexdigest(),finite=int(np.isfinite(scores).sum()))
    if 'jittor' in sys.modules:
        import jittor as jt
        rec['fallback']=jt.core.backend_fallback_count()
        assert not rec['fallback'] and jt.flags.use_cuda
    with prefix.open('a') as f:print(json.dumps(rec),file=f)
    return result
sampler.Sampler.__call__=capture
def probe():
    x=torch.arange(8,dtype=torch.float32).reshape(1,8)
    a=snapshot(x)
    assert a.tolist()==[list(range(8))]
    a.fill(-1)
    assert snapshot(x).tolist()==[list(range(8))]
    import inspect
    global original, real_sample
    from types import SimpleNamespace
    old, caller = original, real_sample
    def synthetic(batch):
        return capture(None, None, batch)
    try:
        real_sample = synthetic.__code__
        original = lambda _, x, batch: batch
        batch=SimpleNamespace(num_reqs=2,num_draft_tokens=0)
        assert not capturing() and synthetic(batch) is batch
        (root/'engine.json').write_text('{}')
        assert capturing()
        try:
            synthetic(batch)
        except AssertionError:
            pass
        else:
            raise RuntimeError('multi-request sample not rejected')
        print('PASS warmup excluded, formal guard retained')
    finally:
        original,real_sample=old,caller
        (root/'engine.json').unlink(missing_ok=True)
    assert 'self.sampler(logits, input_batch)' in inspect.getsource(real_sample)
    assert sampler.Sampler.__call__ is capture
    print('PASS V2 scores copy',sampler.Sampler.__call__ is capture)
