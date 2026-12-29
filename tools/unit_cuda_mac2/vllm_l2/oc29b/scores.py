import os,json,sys,hashlib
from pathlib import Path
import numpy as np
from vllm.v1.worker import gpu_model_runner as runner
import torch

root=Path(os.environ['OUT'])
assert hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest()=='3970d7b764f80847842e10fc20f0e3f4f3da84cd97d042bb92db6e99147337e2'
original=runner.GPUModelRunner._sample
def snapshot(x):
    return x.detach().float().cpu().numpy().copy()
def capture(self,logits,spec_decode_metadata):
    assert spec_decode_metadata is None and logits.ndim==2 and logits.shape[0]==1
    assert logits.is_cuda and logits.shape[1]>10000
    if self.discard_request_mask.np[:1].all():
        print('V1 dropped incomplete prefill',flush=True)
        return original(self,logits,spec_decode_metadata)
    scores=snapshot(logits)
    result=original(self,logits,spec_decode_metadata)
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
runner.GPUModelRunner._sample=capture
def probe():
    x=torch.arange(8,dtype=torch.float32).reshape(1,8)
    a=snapshot(x)
    assert a.tolist()==[list(range(8))]
    a.fill(-1)
    assert snapshot(x).tolist()==[list(range(8))]
    print('PASS scores copy',runner.GPUModelRunner._sample is capture)
