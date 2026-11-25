from functools import wraps
import json
import os
from pathlib import Path

from swift.infer_engine.vllm_engine import VllmEngine

_infer = VllmEngine._infer_full_async

@wraps(_infer)
async def _infer_audited(self, inputs, generation_config, adapter_request, request_config, request_id=None):
    reply = await _infer(self, inputs, generation_config, adapter_request, request_config, request_id)
    worker, = await self.engine.collective_rpc("jittor_runtime_evidence")
    assert worker["pid"] == worker["guard_pid"] != os.getpid(), worker
    assert worker["parameters_are_jittor_vars"] and worker["device"] == "cuda:0", worker
    assert worker["parameter_count"] > 7_000_000_000, worker
    assert worker["fallback_count"] == worker["fallback_baseline"] == 0, worker
    route = adapter_request.name if adapter_request is not None else "base"
    with Path(os.environ["LORA_AUDIT_OUTPUT"]).open("a") as log:
        log.write(json.dumps({"route": route, **worker}, allow_nan=False) + "\n")
    return reply

VllmEngine._infer_full_async = _infer_audited
