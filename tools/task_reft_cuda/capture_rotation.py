"""Capture the native starting state for a paired ReFT run."""

import json
import os
from pathlib import Path

import numpy as np
from swift.tuners.reft import Reft

prepare_original = Reft.prepare_model


def prepare(model, config, adapter_name):
    result = prepare_original(model, config, adapter_name)
    target = Path(os.environ["T04_REFT_NATIVE_ROTATION_FIXTURE"])
    target.mkdir()
    entries = []
    for name, module in result.model.named_modules():
        if type(module).__name__ != "LoreftIntervention":
            continue
        rotation = module.rotate_layer.parametrizations.weight
        values = {
            "raw": rotation.original,
            "base": rotation[0].base,
            "effective": module.rotate_layer.weight,
            "learned_weight": module.learned_source.weight,
            "learned_bias": module.learned_source.bias,
        }
        index = len(entries)
        np.savez(target / f"{index:02}.npz", **{
            key: value.detach().cpu().float().numpy() for key, value in values.items()
        })
        entries.append({"index": index, "name": name})
    assert len(entries) == 28
    (target / "index.json").write_text(json.dumps(entries, indent=2) + "\n")
    return result


Reft.prepare_model = staticmethod(prepare)
