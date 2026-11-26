import json
import os
from pathlib import Path
import time

import torch
from optimum.gptq.utils import get_device


def cpu_snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, tuple):
        return tuple(map(cpu_snapshot, value))
    if isinstance(value, list):
        return list(map(cpu_snapshot, value))
    if isinstance(value, dict):
        return {name: cpu_snapshot(item) for name, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported GPTQ continuation field {type(value)!r}")


def save_atomic(value, path):
    temp = path.with_suffix(".pending")
    torch.save(cpu_snapshot(value), temp)
    temp.replace(path)


def folder():
    root = Path(os.environ["OMNI_GPTQ_LAYER_CACHE"])
    root.mkdir(exist_ok=True, parents=True)
    return root


def restore(blocks, prefix, layer_inputs, layer_kwargs, quantizers):
    root = folder()
    latest = root / "cursor.pt"
    if not latest.is_file():
        return 0, layer_inputs, layer_kwargs
    checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
    count = checkpoint["next_layer"]
    assert 0 < count <= len(blocks)
    for index in range(count):
        record = torch.load(root / f"layer-{index:02d}.pt", map_location="cpu", weights_only=True)
        device = get_device(blocks[index])
        assert device.type == "cuda"
        with torch.cuda.device(device):
            blocks[index].load_state_dict(record["weights"], strict=True)
        names = record["quantizers"]
        assert names and all(name.startswith(f"{prefix}.{index}.") for name in names)
        quantizers.update({name: (None, *values) for name, values in names.items()})
    print(f"Restored {count}/{len(blocks)} GPTQ layers", flush=True)
    return count, checkpoint["inputs"], checkpoint["kwargs"]


def save(index, blocks, prefix, layer_inputs, layer_kwargs, quantizers):
    root = folder()
    selected = {name: values[1:] for name, values in quantizers.items()
                if name.startswith(f"{prefix}.{index}.")}
    assert selected, index
    save_atomic(dict(weights=dict(blocks[index].state_dict()), quantizers=selected),
                root / f"layer-{index:02d}.pt")
    save_atomic(dict(next_layer=index + 1, inputs=layer_inputs, kwargs=layer_kwargs), root / "cursor.pt")
    print(f"Saved GPTQ layer {index + 1}/{len(blocks)}", flush=True)
    deadline = int(os.environ.get("SLURM_JOB_END_TIME", "0"))
    if index + 1 < len(blocks) and deadline and deadline - time.time() < 8 * 60:
        receipt = Path(os.environ["OMNI_RECEIPTS"])
        (receipt / "continuation.json").write_text(json.dumps(dict(next_layer=index + 1)))
        raise RuntimeError(f"GPTQ layer {index + 2} will resume in a fresh lease")
