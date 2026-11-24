"""Task-local ReFT training bridge using the captured native rotation state."""
import json
import os
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from swift.tuners.reft import Reft
from householder import effective_rotation
from reft_loreft_grad_order import split_inputs


class NativeRotation(torch.nn.Module):
    def __init__(self, raw, base, device):
        super().__init__()
        self.raw_weight = torch.nn.Parameter(torch.tensor(raw, device=device))
        self.register_buffer("rotation_base", torch.tensor(base, device=device), persistent=False)

    @property
    def weight(self):
        return effective_rotation(torch, self.raw_weight, self.rotation_base)

    def forward(self, inputs):
        w = self.weight
        return torch.matmul(inputs.to(w.dtype), w)


def _loreft_forward(self, base, source=None, subspaces=None):
    direct, learned, rotated = split_inputs(base)
    projected = self.act_fn(self.learned_source(learned))
    rotated_base = self.rotate_layer(rotated)
    output = direct + torch.matmul(projected - rotated_base, self.rotate_layer.weight.T)
    return self.dropout(output.to(base.dtype))


_original = Reft.prepare_model


def prepare_model(model, config, adapter_name):
    prepared = _original(model, config, adapter_name)
    fixture = Path(os.environ["T04_REFT_NATIVE_ROTATION_FIXTURE"])
    manifest = json.loads((fixture / "index.json").read_text())
    entries = [(name, module) for name, module in prepared.model.named_modules()
               if module.__class__.__name__ == "LoreftIntervention"]
    assert len(entries) == len(manifest)
    for (name, module), ref in zip(entries, manifest):
        assert ref["name"] == name or ref["name"].endswith("." + name), (name, ref)
        with np.load(fixture / f'{ref["index"]:02}.npz') as state:
            device = module.learned_source.weight.device
            module.rotate_layer = NativeRotation(state["raw"], state["base"], device)
            module.forward_origin = MethodType(_loreft_forward, module)
            with torch.no_grad():
                for name in ("weight", "bias"):
                    parameter = getattr(module.learned_source, name)
                    desired = torch.tensor(state["learned_" + name], dtype=parameter.dtype, device=device)
                    parameter.copy_(desired)
                    checked = parameter.detach().cpu().float().numpy()
                    np.testing.assert_array_equal(checked, state["learned_" + name])
                observed = module.rotate_layer.weight.detach().cpu().float().numpy()
                np.testing.assert_allclose(observed, state["effective"], rtol=2e-5, atol=2e-5)
    print("REFT_SHARED_INIT_MATCH", len(entries), flush=True)
    return prepared


Reft.prepare_model = staticmethod(prepare_model)
