import ast
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch
import torchvision
import transformers
import flash_attn

source, out = map(Path, sys.argv[1:])
import jittor as jt

assert torch.cuda.device_count() == 2
for index in range(2):
    device = f"cuda:{index}"
    value = torch.ones((2, 2), device=device)
    result = value @ value
    assert isinstance(result, jt.Var) and str(result.device) == device
    assert result.cpu().tolist() == [[2.0, 2.0], [2.0, 2.0]]
assert jt.core.backend_fallback_count() == 0
assert flash_attn._jittor_flash_attn_stub
print("JITTOR_IMPORTS", torch.__file__, torchvision.__file__, flash_attn.__file__, flush=True)
assert transformers.__version__ == "4.55.2"
raw = source.read_bytes()
assert hashlib.sha256(raw).hexdigest() == "d7fdbeff50ea781d7919be2a889e8a6fb85e06e3741a4f2cea7ef92f7443d8c5"
tree = ast.parse(raw, filename=str(source))
weather = Path(os.environ["MLLM_WEATHER_AUDIO"])
assert hashlib.sha256(weather.read_bytes()).hexdigest() == "cb86b70e0c77767a97c7a6faebf520cd0ac73b948540a497560d5b2fbef3744c"
pin, engine, urls, batch_rows = [], [], [], []
for node in ast.walk(tree):
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "os.environ['CUDA_VISIBLE_DEVICES']":
        pin.append(node)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "TransformersEngine":
        engine.append(node)
    if isinstance(node, ast.Constant) and node.value == "http://modelscope-open.oss-cn-hangzhou.aliyuncs.com/images/weather.wav":
        urls.append(node)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "InferRequest":
        for keyword in node.keywords:
            if keyword.arg is None and isinstance(keyword.value, ast.Name) and keyword.value.id == "data":
                batch_rows.append(keyword)
assert len(pin) == len(engine) == len(batch_rows) == 1 and len(urls) == 2
batch_rows[0].value = ast.Call(func=ast.Name(id="_request_fields", ctx=ast.Load()),
                              args=[batch_rows[0].value], keywords=[])

def request_fields(row):
    row = dict(row)
    assert row.pop("dataset") == "speech_asr/speech_asr_aishell1_trainsets"
    messages = row["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    # The final assistant message is the held-out ASR label.
    row["messages"] = messages[:-1]
    return row
tail_only = os.environ.get("MLLM_TAIL_GATE") == "1"
if tail_only:
    batch_call, = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == "infer_batch"]
    batch_call.args[1] = ast.Subscript(value=batch_call.args[1], slice=ast.Slice(lower=ast.Constant(960)), ctx=ast.Load())
for literal in urls:
    literal.value = str(weather)
tree.body.remove(pin[0])
reference_map = json.loads(Path(os.environ["MLLM_NATIVE_RECEIPT"]).read_text())["placement"]
assert set(reference_map.values()) == {"0", "1"}
reference_map = {module: int(device) for module, device in reference_map.items()}
engine[0].keywords.append(ast.keyword(arg="device_map", value=ast.parse(repr(reference_map), mode="eval").body))
from swift import TransformersEngine
from swift.hub.hub import MSHub
from datasets import Dataset
import csv
import shutil
import zipfile

original_load = MSHub.load_dataset
def local_validation(cls, dataset_id, subset_name, split, **kwargs):
    if dataset_id != "speech_asr/speech_asr_aishell1_trainsets":
        return original_load(dataset_id, subset_name, split, **kwargs)
    assert subset_name == "default" and split == "validation"
    csv_path = Path(os.environ["MLLM_VALIDATION_CSV"])
    assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == "8ffada3891f783e2228031a14aaf2c6a14c09f766bb024ec52ddcad80dcf1130"
    root = Path.cwd() / "validation_audio"
    root.mkdir()
    with csv_path.open() as stream, zipfile.ZipFile(os.environ["MLLM_VALIDATION_ZIP"]) as archive:
        rows = list(csv.DictReader(stream))
        assert len(rows) == 14326
        for row in rows:
            relative = Path(row["Audio:FILE"])
            assert not relative.is_absolute() and ".." not in relative.parts
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(relative.as_posix()) as origin, path.open("xb") as dest:
                shutil.copyfileobj(origin, dest)
            row["Audio:FILE"] = str(path)
    return Dataset.from_list(rows)
MSHub.load_dataset = classmethod(local_validation)

init = TransformersEngine.__init__
infer = TransformersEngine.infer
visits = Counter()
placement = {}
phases = []

def checked_init(self, *args, **kwargs):
    init(self, *args, **kwargs)
    placement.update({k: str(v) for k, v in self.model.hf_device_map.items()})
    def count(module, inputs, result):
        if isinstance(result, (tuple, list)) and result:
            result = result[0]
        if isinstance(result, torch.Tensor):
            visits[str(result.device)] += 1
    count_layers = 0
    for name, module in self.model.named_modules():
        if name.rsplit(".", 1)[-1].isdigit() and ".layers." in name:
            module.register_forward_hook(count)
            count_layers += 1
    assert count_layers
    print("PLACEMENT", json.dumps(placement), flush=True)

def record(before, payload):
    active = visits - before
    assert all(active[f"cuda:{i}"] for i in range(2)), active
    assert jt.core.backend_fallback_count() == 0
    payload["backend_fallback_count"] = 0
    payload["flash_attention_backend"] = flash_attn.flashattn_jittor_backend()
    assert payload["flash_attention_backend"] != "math"
    payload["layer_outputs"] = dict(active)
    payload["peak_cuda_allocated"] = [torch.cuda.max_memory_allocated(i) for i in range(2)]
    phases.append(payload)
    out.write_text(json.dumps({"placement": placement, "phases": phases}, ensure_ascii=False, indent=2) + "\n")

def identify(value):
    if isinstance(value, list):
        return [identify(v) for v in value]
    if isinstance(value, dict):
        return {k: identify(v) for k, v in value.items()}
    if isinstance(value, str) and value.endswith(".wav") and not value.startswith(("http:", "https:")):
        path = Path(value)
        if path.is_file():
            return {"basename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return value

def checked_infer(self, requests, config, *args, **kwargs):
    inputs = [identify({"messages": request.messages, "audios": request.audios}) for request in requests]
    before = visits.copy()
    result = infer(self, requests, config, *args, **kwargs)
    if config.stream:
        assert len(requests) == 1
        def collect():
            pieces = []
            finish = None
            for chunk in result[0]:
                if chunk is not None:
                    choice = chunk.choices[0]
                    pieces.append(choice.delta.content or "")
                    finish = choice.finish_reason or finish
                yield chunk
            assert finish and "".join(pieces).strip()
            record(before, {"mode": "stream", "text": "".join(pieces), "finish": finish, "inputs": inputs})
        return [collect()]
    assert len(requests) == len(result) == (40 if tail_only else 1000)
    texts = [item.choices[0].message.content for item in result]
    assert all(x is None or isinstance(x, str) for x in texts)
    texts = [x or "" for x in texts]
    finishes = [item.choices[0].finish_reason for item in result]
    record(before, {"mode": "batch", "responses": texts, "inputs": inputs,
                    "finishes": finishes, "empty_responses": sum(not x.strip() for x in texts)})
    return result

TransformersEngine.__init__ = checked_init
TransformersEngine.infer = checked_infer
exec(compile(ast.fix_missing_locations(tree), str(source), "exec"), {"__name__": "__main__", "__file__": str(source), "_request_fields": request_fields})
assert [p["mode"] for p in phases] == ["batch", "stream", "stream"]
