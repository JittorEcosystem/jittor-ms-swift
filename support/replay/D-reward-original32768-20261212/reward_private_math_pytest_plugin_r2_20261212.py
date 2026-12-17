"""D-private original export provenance; no modification to official assertions."""
import json,os
from pathlib import Path
from reward_private_pow_sdpa_adapter_r2_20261212 import install
_STATS=None

def pytest_configure(config):
    global _STATS
    _STATS=install()
    # Observe the original provider after its own sampling/tokenization.
    # Never replace its result or draw any random numbers in this observer.
    import hashlib,numpy as np
    from swift.pipelines.export.quant import QuantEngine
    original=QuantEngine._get_quant_dataset
    def observed_dataset(self,*args,**kwargs):
        result=original(self,*args,**kwargs)
        assert len(result)==1
        value=result[0]['input_ids']
        if hasattr(value,'detach'):value=value.detach().cpu().numpy()
        value=np.asarray(value,dtype=np.int64).reshape(1,-1)
        reference=Path('/home/xinshen/_state/jittor-ms-swift-cuda-20261102/server-codex/migration-20261108/workers/support-unit-sol-d/evidence/reward-gptq-original/native-norm32768-253509/frozen-first-norm/token_ids.npy')
        native=np.load(reference)
        r=dict(original_provider_unchanged=True,shape=list(value.shape),values_sha256=hashlib.sha256(value.tobytes()).hexdigest(),frozen_original_match=bool(value.shape==native.shape and value.tobytes()==native.tobytes()))
        Path(os.environ['D_REWARD_CALIBRATION_FRAME_REPORT']).write_text(json.dumps(r,indent=2)+'\n')
        assert r['frozen_original_match'],r
        return result
    QuantEngine._get_quant_dataset=observed_dataset

def pytest_sessionfinish(session,exitstatus):
    import jittor as jt
    r=dict(step=os.environ['SLURM_JOB_ID']+'.'+os.environ['SLURM_STEP_ID'],
           pytest_exit=int(exitstatus),stats=dict(_STATS),fallback=jt.core.backend_fallback_count(),
           sleef_library_sha256=os.environ['D_REWARD_SLEEF_SHA256'],
           efficient_library_sha256=os.environ['D_REWARD_EFFICIENT_SHA256'])
    Path(os.environ['D_REWARD_PRIVATE_MATH_REPORT']).write_text(json.dumps(r,indent=2)+'\n')
    if int(exitstatus)==0:
        assert r['fallback']==0 and r['stats']['cpu_pow_calls']>=24
        assert r['stats']['efficient_attention_calls']==144,r
