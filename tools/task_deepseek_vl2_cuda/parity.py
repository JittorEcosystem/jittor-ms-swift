"""Paired probe for the official short DeepSeek-VL2 LoRA run."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file
from swift.callbacks.base import TrainerCallback
from swift.callbacks.mapping import callbacks_map
from swift.dataloader.shard import BatchSamplerShard


def as_numpy(value):
    return value.detach().float().cpu().numpy()


def digest(value):
    source_shape = tuple(value.shape)
    if value.dtype in (torch.bfloat16, torch.float16):
        value = value.float()
    array = np.ascontiguousarray(value.detach().cpu().numpy())
    assert np.isfinite(array).all()
    return [source_shape, str(array.dtype), hashlib.sha256(array.tobytes()).hexdigest()]


class DeepSeekVL2Parity(TrainerCallback):
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.output = Path(os.environ["DSVL2_TRACE"])
        self.initial = Path(os.environ["DSVL2_INITIAL"])
        self.reference = os.environ["DSVL2_RUNTIME"] == "native"
        self.trainables = {name: p for name, p in model.named_parameters() if p.requires_grad}
        assert self.trainables and all(".lora_" in name for name in self.trainables)
        self.frozen = {name: p for name, p in model.named_parameters() if not p.requires_grad
                       and (name.endswith("vision.patch_embed.proj.weight")
                            or "projector" in name or name.endswith("language.model.embed_tokens.weight"))}
        assert self.frozen
        self.frozen_before = {name: digest(p.reshape(-1)[::997]) for name, p in self.frozen.items()}
        if self.reference:
            save_file({name: as_numpy(p) for name, p in self.trainables.items()}, self.initial)
        else:
            weights = load_file(self.initial)
            assert set(weights) == set(self.trainables)
            with torch.no_grad():
                for name, p in self.trainables.items():
                    p.copy_(torch.from_numpy(weights[name]).to(device=p.device, dtype=p.dtype))
        self.samples = []
        self.steps = []
        self.previous_params = {name: as_numpy(p).reshape(-1)[::97].copy()
                                for name, p in self.trainables.items()}
        previous_training_step = self.trainer.training_step
        previous_clip = self.trainer.accelerator.clip_grad_norm_

        def training_step(model, inputs, *pos, **kw):
            sample = {key: digest(inputs[key]) for key in ("input_ids", "labels", "attention_mask", "images", "images_seq_mask", "images_spatial_crop")
                      if inputs.get(key) is not None}
            assert {"labels", "input_ids", "images"}.issubset(sample)
            self.samples.append(sample)
            return previous_training_step(model, inputs, *pos, **kw)

        def clip(*pos, **kw):
            grads = {name: as_numpy(p.grad).reshape(-1)[::97] for name, p in self.trainables.items()
                     if p.grad is not None}
            assert grads and all(np.isfinite(value).all() for value in grads.values())
            self.steps.append({"gradient_names": sorted(grads), "gradient_norm": {
                name: float(np.linalg.norm(value)) for name, value in grads.items()},
                "signed_gradients": {name: value[:16].tolist() for name, value in grads.items()}})
            return previous_clip(*pos, **kw)

        self.trainer.training_step = training_step
        self.trainer.accelerator.clip_grad_norm_ = clip

    def on_step_end(self, args, state, control, **kwargs):
        step = self.steps[-1]
        current = {name: as_numpy(p).reshape(-1)[::97].copy()
                   for name, p in self.trainables.items()}
        changes = {name: value - self.previous_params[name] for name, value in current.items()}
        step["update"] = {name: float(np.linalg.norm(value)) for name, value in changes.items()}
        step["signed_updates"] = {name: value[:16].tolist() for name, value in changes.items()}
        self.previous_params = current
        assert len(self.steps) == state.global_step

    def on_train_end(self, args, state, control, **kwargs):
        assert len(self.steps) == state.global_step == 3
        assert all(digest(p.reshape(-1)[::997]) == self.frozen_before[name] for name, p in self.frozen.items())
        losses = [row["loss"] for row in state.log_history if "loss" in row]
        self.output.write_text(json.dumps(dict(samples=self.samples, steps=self.steps, losses=losses)) + "\n")


original_batches = BatchSamplerShard.__iter__


def paired_batches(sampler):
    path = Path(os.environ["DSVL2_INITIAL"]).with_suffix(".batches.json")
    if os.environ["DSVL2_RUNTIME"] == "native":
        batches = list(original_batches(sampler))
        temporary = path.with_suffix(".part")
        temporary.write_text(json.dumps(batches) + "\n")
        temporary.replace(path)
    else:
        batches = json.loads(path.read_text())
    assert len(batches) == len(sampler)
    yield from batches


BatchSamplerShard.__iter__ = paired_batches
callbacks_map["deepseek_vl2_parity"] = DeepSeekVL2Parity
