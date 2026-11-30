from collections import Counter
import contextlib
import dataclasses
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import re
import runpy
import sys

mode, backend, output = sys.argv[1:]
if backend == "jittor":
    from jittor_adapters.deepspeed import arm
    assert arm()
    import jittor

import torch
import transformers
from swift.infer_engine import TransformersEngine

assert torch.cuda.device_count() == 1
assert transformers.__version__ == "4.57.6"
if backend == "jittor":
    resources = Path(jittor.__file__).resolve().parent / "compat/shim/resources"
    assert Path(torch.__file__).resolve().parent == (resources / "torch").resolve()
    from jittor.compat.shim.backends import flash_attention
    probe = torch.zeros(1024, dtype=torch.bfloat16 if mode == "vl" else torch.float16, device="cuda")
    assert probe.float().sum().item() == 0.0
else:
    assert not any(name == "jittor" or name.startswith("jittor.") for name in sys.modules)

capture = {"mode": mode, "backend": backend, "torch": torch.__version__, "transformers": transformers.__version__}
if mode == "vl":
    import requests

    image_url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
    original_get = requests.Session.get

    @functools.wraps(original_get)
    def record_image(session, url, *args, **kwargs):
        response = original_get(session, url, *args, **kwargs)
        if url == image_url:
            response.raise_for_status()
            capture["image_sha256"] = hashlib.sha256(response.content).hexdigest()
        return response

    requests.Session.get = record_image

infer = TransformersEngine.infer

@functools.wraps(infer)
def record(engine, requests, *args, **kwargs):
    capture["requests"] = [dataclasses.asdict(request) for request in requests]
    precision = torch.bfloat16 if mode == "vl" else torch.float16
    parameters = list(engine.model.named_parameters())
    before = Counter(str(param.dtype) for _, param in parameters)
    print("LOADED_PARAMETER_DTYPES", dict(before), file=sys.stderr)
    if backend == "jittor":
        # The shim may initialize checkpoint destinations in FP32 even when
        # Swift has selected a 16-bit model dtype. Preserve floating buffers.
        with torch.no_grad():
            for _, param in parameters:
                if param.dtype == torch.float32:
                    param.assign(param.to(dtype=precision).detach())
    after = Counter(str(param.dtype) for _, param in parameters)
    assert set(after) == {str(precision)}, dict(after)
    capture["parameter_dtypes"] = dict(after)
    weight = next(engine.model.parameters())
    capture["dtype"] = str(weight.dtype)
    capture["device"] = str(weight.device)
    capture["attention"] = engine.model.config._attn_implementation
    assert capture["dtype"] == ("torch.bfloat16" if mode == "vl" else "torch.float16"), capture["dtype"]
    assert capture["device"].startswith("cuda"), capture["device"]
    assert capture["attention"] == "flash_attention_2", capture["attention"]
    print("OFFICIAL_MODEL_READY", capture["dtype"], capture["device"], capture["attention"], file=sys.stderr)
    if backend == "jittor":
        assert flash_attention.load_backend() is not None, flash_attention.last_error()
        print("JITTOR_FLASH_READY", flash_attention.backend_name(), file=sys.stderr)
    if backend == "jittor" and mode == "text":
        import flash_attn
        from transformers import modeling_flash_attention_utils

        dense_flash_attention = flash_attn.flash_attn_func

        @functools.wraps(dense_flash_attention)
        def dense_with_contiguous_qkv(q, k, v, *args, **kwargs):
            return dense_flash_attention(q.contiguous(), k.contiguous(), v.contiguous(), *args, **kwargs)

        flash_attn.flash_attn_func = dense_with_contiguous_qkv
        if modeling_flash_attention_utils._flash_fn is not None:
            modeling_flash_attention_utils._flash_fn = dense_with_contiguous_qkv
    result = infer(engine, requests, *args, **kwargs)
    capture["embeddings"] = [response.data[0].embedding for response in result]
    return result

TransformersEngine.infer = record
script = Path(os.environ["SWIFT_SOURCE"]) / "examples/infer/demo_embedding.py"
scores = io.StringIO()
with contextlib.redirect_stdout(scores):
    if mode == "vl":
        runpy.run_path(str(script), run_name="__main__")
    else:
        runpy.run_path(str(script))["run_qwen3_emb"]()
print(scores.getvalue(), end="")
capture["score"] = float(re.findall(r"^scores:\s*([-+0-9.eE]+)\s*$", scores.getvalue(), re.MULTILINE)[-1])
if mode == "vl":
    assert "image_sha256" in capture
Path(output).write_text(json.dumps(capture, ensure_ascii=False) + "\n")
