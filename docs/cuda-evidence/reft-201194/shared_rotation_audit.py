"""Set the same real PyTorch initial state on both backends for parity."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from swift.tuners.reft import Reft
from swift.trainers.seq2seq_trainer import Seq2SeqTrainer
from transformers import TrainerCallback

original = Reft.prepare_model
original_init = Seq2SeqTrainer.__init__
rotations = []


class KeepHouseholderSigns(TrainerCallback):
    def on_optimizer_step(self, args, state, control, **kwargs):
        model = kwargs["model"]
        modules = [m for m in model.modules() if type(m).__name__ == "LoreftIntervention"]
        assert len(modules) == len(rotations) == 28
        with torch.no_grad():
            for module, signs in zip(modules, rotations):
                raw = module.rotate_layer.parametrizations.weight.original
                indices = torch.arange(raw.shape[-1], dtype=torch.long, device=raw.device)
                signs = signs.to(raw.device)
                raw[indices, indices] = signs
                if state.global_step == 0:
                    assert torch.equal(raw.diagonal(), signs)
        if state.global_step == 0:
            print("REFT_HOUSEHOLDER_SIGNS_RESTORED", len(modules), flush=True)
        return control


def initialize(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    self.add_callback(KeepHouseholderSigns())


Seq2SeqTrainer.__init__ = initialize

def prepare(model, config, adapter_name):
    result = original(model, config, adapter_name)
    fixture = Path(os.environ["T04_REFT_NATIVE_ROTATION_FIXTURE"])
    manifest = json.loads((fixture / "index.json").read_text())
    modules = [(name, module) for name, module in result.model.named_modules()
               if module.__class__.__name__ == "LoreftIntervention"]
    assert len(modules) == len(manifest) == 28
    with torch.no_grad():
        for (name, module), record in zip(modules, manifest):
            assert record["name"] == name or record["name"].endswith("." + name)
            with np.load(fixture / f'{record["index"]:02}.npz') as saved:
                rotation = module.rotate_layer.parametrizations.weight
                for dest, key in ((rotation.original, "raw"), (rotation[0].base, "base"),
                                  (module.learned_source.weight, "learned_weight"),
                                  (module.learned_source.bias, "learned_bias")):
                    dest.copy_(torch.tensor(saved[key], dtype=dest.dtype, device=dest.device))
                raw = rotation.original
                signs = raw.diagonal().detach().clone()
                assert torch.all(signs.abs() == 1).item()
                rotations.append(signs)
                np.testing.assert_allclose(module.rotate_layer.weight.detach().cpu().float().numpy(),
                                           saved["effective"], rtol=2e-5, atol=2e-5)
    print("REFT_SHARED_INIT_MATCH", len(modules), flush=True)
    return result

Reft.prepare_model = staticmethod(prepare)
