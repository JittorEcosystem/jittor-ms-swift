"""Collect runtime evidence from the vLLM worker after each completed request."""

from functools import wraps
import json
import os
from pathlib import Path

from swift.infer_engine.vllm_engine import VllmEngine


async def record(engine, stream):
    worker, = await engine.collective_rpc('jittor_runtime_evidence')
    assert worker['pid'] == worker['guard_pid'] != os.getpid(), worker
    assert worker['parameters_are_jittor_vars'] and worker['device'] == 'cuda:0', worker
    assert worker['parameter_count'] > 7_000_000_000, worker
    assert worker['fallback_count'] == worker['fallback_baseline'] == 0, worker
    with Path(os.environ['AGENT_AUDIT_OUTPUT']).open('a') as log:
        log.write(json.dumps({'stream': stream, **worker}, allow_nan=False) + '\n')


infer_full = VllmEngine._infer_full_async
infer_stream = VllmEngine._infer_stream_async


@wraps(infer_full)
async def audited_full(self, *args, **kwargs):
    result = await infer_full(self, *args, **kwargs)
    await record(self.engine, False)
    return result


@wraps(infer_stream)
async def audited_stream(self, *args, **kwargs):
    async for result in infer_stream(self, *args, **kwargs):
        yield result
    await record(self.engine, True)


VllmEngine._infer_full_async = audited_full
VllmEngine._infer_stream_async = audited_stream
