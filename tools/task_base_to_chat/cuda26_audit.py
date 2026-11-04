"""Public Trainer callback for the CUDA-26 one-step SFT run."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from swift.callbacks import TrainerCallback, callbacks_map


def _sha_tensor(parameter):
    value = np.ascontiguousarray(parameter.detach().float().cpu().numpy())
    return hashlib.sha256(value.view(np.uint8)).hexdigest()


def _write(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temp.replace(target)


class Cuda26Audit(TrainerCallback):
    def __init__(self, args, trainer):
        self.trainer = trainer
        self.path = os.environ["CUDA26_TRAIN_RECEIPT"]
        self.receipt = {"callback_loaded": True, "losses": [], "optimizer_steps": []}

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        model = model or self.trainer.model
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not trainable or any(p.device.type != "cuda" for p in trainable.values()):
            raise AssertionError("trainable LoRA tensors must reside on CUDA")
        lora = {name: p for name, p in trainable.items() if "lora_" in name}
        if not lora:
            raise AssertionError("public SFT did not expose trainable LoRA parameters")
        self.model = model
        self.before = {name: _sha_tensor(p) for name, p in lora.items()}
        self.previous = self.before
        self.receipt.update({
            "device": str(next(iter(trainable.values())).device),
            "trainable_tensor_count": len(trainable),
            "trainable_lora_tensor_count": len(lora),
            "before_lora_sha256": self.before,
            "base_model_training": bool(model.training),
        })
        _write(self.path, self.receipt)

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "loss" in logs:
            loss = float(logs["loss"])
            if not np.isfinite(loss):
                raise AssertionError("SFT emitted a non-finite training loss")
            self.receipt["losses"].append({"step": int(state.global_step), "loss": loss})
        _write(self.path, self.receipt)

    def on_step_end(self, args, state, control, **kwargs):
        current = {name: _sha_tensor(p) for name, p in self.model.named_parameters()
                   if p.requires_grad and "lora_" in name}
        changed = sorted(name for name, before in self.previous.items()
                         if current.get(name) != before)
        self.receipt["optimizer_steps"].append({
            "step": int(state.global_step),
            "changed_lora_tensors": changed,
        })
        self.previous = current
        _write(self.path, self.receipt)

    def on_train_end(self, args, state, control, **kwargs):
        after = {name: _sha_tensor(p) for name, p in self.model.named_parameters()
                 if p.requires_grad and "lora_" in name}
        changed = sorted(name for name, before in self.before.items()
                         if after.get(name) != before)
        self.receipt.update({
            "global_step": int(state.global_step),
            "after_lora_sha256": after,
            "changed_lora_tensors": changed,
        })
        _write(self.path, self.receipt)
        if state.global_step != 1 or not changed or not self.receipt["losses"]:
            raise AssertionError("expected one finite-loss optimizer step with a changed LoRA tensor")


callbacks_map["cuda26_audit"] = Cuda26Audit
