from collections.abc import Mapping
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
from pathlib import Path

import torch
from swift.pipelines.export.quant import QuantEngine


def update_hash(digest, value):
    if isinstance(value, torch.Tensor):
        payload = value.detach().cpu().contiguous()
        dtype = str(payload.dtype)
        if payload.dtype == torch.bfloat16:
            payload = payload.float()
        digest.update(json.dumps(["tensor", dtype, list(payload.shape)]).encode())
        digest.update(payload.numpy().tobytes(order="C"))
    elif isinstance(value, Mapping):
        digest.update(b"{")
        for name, child in sorted(value.items()):
            update_hash(digest, name)
            update_hash(digest, child)
        digest.update(b"}")
    elif isinstance(value, (list, tuple)):
        digest.update(b"[")
        for child in value:
            update_hash(digest, child)
        digest.update(b"]")
    else:
        digest.update(json.dumps([type(value).__name__, value], separators=(",", ":"), allow_nan=False).encode())


@contextmanager
def checkpoint_calibration():
    root = Path(os.environ["OMNI_CALIBRATION_CACHE"])
    receipt = Path(os.environ["OMNI_RECEIPTS"])
    root.mkdir(parents=True, exist_ok=True)
    original = QuantEngine._prepare_gptq_dataset

    @wraps(original)
    def prepare(engine, examples, batch_size=1, *args, **kwargs):
        assert batch_size == 1 and len(examples) == 256, (batch_size, len(examples))
        output = []
        reused = 0
        for index, example in enumerate(examples):
            digest = hashlib.sha256()
            update_hash(digest, example)
            path = root / f"{index:03d}-{digest.hexdigest()}.pt"
            if path.is_file():
                batch = torch.load(path, map_location="cpu", weights_only=True)
                reused += 1
            else:
                batch = original(engine, [example], batch_size, *args, **kwargs)[0]
                args_file = path.with_suffix(f".{os.getpid()}.pending")
                torch.save(batch, args_file)
                args_file.replace(path)
            assert isinstance(batch, dict)
            assert "input_ids" in batch or "inputs_embeds" in batch
            output.append(batch)
            if (index + 1) % 16 == 0 or index == 0:
                print(f"Omni calibration checkpoint {index + 1}/256 (reused {reused})", flush=True)
        (receipt / "calibration-checkpoint.json").write_text(json.dumps(dict(
            examples=len(output), reused_examples=reused,
        ), indent=2))
        return output

    QuantEngine._prepare_gptq_dataset = prepare
    try:
        yield
    finally:
        QuantEngine._prepare_gptq_dataset = original
