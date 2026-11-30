"""Set the same real PyTorch initial state on both backends for parity."""
import json
import os
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from pyreft.interventions import LoreftIntervention
from swift.tuners.reft import Reft
from swift.trainers.seq2seq_trainer import Seq2SeqTrainer
from transformers import TrainerCallback

original = Reft.prepare_model
load_intervention_original = LoreftIntervention.load_state_dict


def load_intervention(self, state_dict, *args, **kwargs):
    if "REFT_RESUME_FROM" not in os.environ:
        return load_intervention_original(self, state_dict, *args, **kwargs)
    # Keep the original initialized parametrization and its storage layout.
    # The inference loader rebuilds it around the exported effective rotation.
    learned = {key: state_dict[key] for key in ("weight", "bias")}
    self.learned_source.load_state_dict(learned, strict=True)
    self._reft_saved_effective = state_dict["rotate_layer"].detach()


LoreftIntervention.load_state_dict = load_intervention
original_init = Seq2SeqTrainer.__init__
rotations = []


def interventions(model):
    modules = [m for m in model.modules() if type(m).__name__ == "LoreftIntervention"]
    assert len(modules) == 28
    return modules


class KeepHouseholderSigns(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        weights = {
            f"{i:02}": module.rotate_layer.parametrizations.weight.original.detach().cpu().float().numpy()
            for i, module in enumerate(interventions(kwargs["model"]))
        }
        temporary = checkpoint / "reft-raw.tmp"
        with temporary.open("wb") as stream:
            np.savez(stream, **weights)
        os.replace(temporary, checkpoint / "reft-raw.npz")
        return control

    def on_train_begin(self, args, state, control, **kwargs):
        if "REFT_RESUME_FROM" not in os.environ:
            return control
        checkpoint = Path(os.environ["REFT_RESUME_FROM"])
        expected = json.loads((checkpoint / "trainer_state.json").read_text())["global_step"]
        assert state.global_step == expected
        optimizer = kwargs["optimizer"]
        assert len(optimizer.state) == 84
        assert all(float(value["step"].item() if hasattr(value["step"], "item") else value["step"]) == expected
                   for value in optimizer.state.values())
        saved = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=False)
        restored = optimizer.state_dict()
        assert restored["param_groups"] == saved["param_groups"]
        assert restored["state"].keys() == saved["state"].keys()
        for index, live in restored["state"].items():
            for key in ("step", "exp_avg", "exp_avg_sq"):
                a = live[key].detach().cpu().float().numpy() if hasattr(live[key], "detach") else live[key]
                b = saved["state"][index][key]
                b = b.detach().cpu().float().numpy() if hasattr(b, "detach") else b
                np.testing.assert_array_equal(a, b, err_msg=f"{index} {key}")
        scheduler = kwargs["lr_scheduler"]
        loaded_schedule = torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=False)
        assert scheduler.state_dict() == loaded_schedule
        print("REFT_OPTIMIZER_SCHEDULER_RESTORED_EXACT", len(restored["state"]), flush=True)
        print("REFT_RESUME_BEGIN", state.global_step, flush=True)
        return control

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


load_original = Seq2SeqTrainer._load_from_checkpoint


def load_checkpoint(self, resume_from_checkpoint, model=None):
    target = os.environ.get("REFT_RESUME_FROM")
    if target is None or Path(target).resolve() != Path(resume_from_checkpoint).resolve():
        return load_original(self, resume_from_checkpoint, model=model)

    # Swift has already loaded the ReFT inference weights. Restore the original
    # Householder gauge before the normal Trainer optimizer/scheduler restore.
    checkpoint = Path(target)
    assert self.args.tuner_type == "reft"
    assert len(list((checkpoint / "reft").glob("intkey_*.bin"))) == 28
    rotations.clear()
    with torch.no_grad(), np.load(checkpoint / "reft-raw.npz") as saved:
        for i, module in enumerate(interventions(self.model if model is None else model)):
            parameter = module.rotate_layer.parametrizations.weight
            raw = parameter.original
            effective = module._reft_saved_effective
            del module._reft_saved_effective
            raw.copy_(torch.tensor(saved[f"{i:02}"], dtype=raw.dtype, device=raw.device))
            signs = raw.diagonal().detach().clone()
            assert torch.all(signs.abs() == 1).item()
            rotations.append(signs)
            torch.testing.assert_close(module.rotate_layer.weight, effective, rtol=2e-5, atol=2e-5)


Seq2SeqTrainer._load_from_checkpoint = load_checkpoint


def stable_householder(module):
    import jittor as jt

    householder = module.rotate_layer.parametrizations.weight[0]

    def execute(self, raw):
        # Round once after the reduction. Rounding intermediate GPU sums
        # in float32 can cross BF16 rounding boundaries after a restart.
        rows, cols = raw.shape
        with jt.flag_scope(amp_reg=0):
            raw64 = raw.to(torch.float64)
            identity = torch.eye(rows, cols, device=raw.device, dtype=torch.float64)
            lower = raw64.tril(diagonal=-1)
            reflected = identity
            for column in reversed(range(cols)):
                vector = lower[:, column:column + 1] + identity[:, column:column + 1]
                tau = 2.0 / vector.square().sum()
                reflected = reflected - tau * vector * (vector * reflected).sum(dim=0, keepdim=True)
            signs = raw.diagonal().detach().to(torch.int32).to(torch.float64)
            with torch.no_grad():
                basis = self.base.to(torch.float64)
            return (basis @ (reflected * signs.unsqueeze(0))).to(raw.dtype)

    householder.forward = MethodType(execute, householder)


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
    if os.environ.get("JITTOR_TORCH_SHIM") == "1":
        for _, module in modules:
            stable_householder(module)
    print("REFT_SHARED_INIT_MATCH", len(modules), flush=True)
    return result

Reft.prepare_model = staticmethod(prepare)
