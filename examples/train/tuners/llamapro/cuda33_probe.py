"""Task-local instrumentation for the public Swift LLaMAPro training route."""
import json
import hashlib
import os
import re
from pathlib import Path

from swift.callbacks.mapping import callbacks_map
from transformers import TrainerCallback


class Cuda33LLaMAProProbe(TrainerCallback):
    NEW_BLOCKS = {12, 25}

    def __init__(self, args, trainer):
        self.trainer = trainer
        self.metrics_path = Path(os.environ["CUDA33_METRICS"])
        self.initial = {}
        self.old_hashes = {}
        self.gradient_steps = []
        self.trainable_names = []

    def on_train_begin(self, args, state, control, **kwargs):
        model = self.trainer.model
        blocks = set()
        old_trainable = []
        for name, parameter in model.named_parameters():
            match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if match is None:
                continue
            index = int(match.group(1))
            blocks.add(index)
            if index in self.NEW_BLOCKS:
                if not parameter.requires_grad:
                    raise AssertionError(f"new block parameter is frozen: {name}")
                self.trainable_names.append(name)
                self.initial[name] = parameter.detach().cpu().clone()
            elif parameter.requires_grad:
                old_trainable.append(name)
            else:
                self.old_hashes[name] = hashlib.sha256(
                    parameter.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        if blocks != set(range(26)):
            raise AssertionError(f"expanded Qwen2 must expose layers 0..25; saw {sorted(blocks)}")
        if old_trainable:
            raise AssertionError(f"original block parameters unexpectedly trainable: {old_trainable[:20]}")
        if not self.initial:
            raise AssertionError("no parameters found in the two added blocks")

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        model = model or self.trainer.model
        per_block = {index: {"parameters": 0, "grad_parameters": 0, "nonzero_grad_parameters": 0,
                             "grad_l2": 0.0} for index in self.NEW_BLOCKS}
        for name, parameter in model.named_parameters():
            match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if match is None or int(match.group(1)) not in self.NEW_BLOCKS:
                continue
            block = per_block[int(match.group(1))]
            block["parameters"] += 1
            if parameter.grad is not None:
                grad = parameter.grad.detach().float()
                norm = float(grad.norm().item())
                block["grad_parameters"] += 1
                block["nonzero_grad_parameters"] += int(norm > 0)
                block["grad_l2"] += norm * norm
        for record in per_block.values():
            record["grad_l2"] = record["grad_l2"] ** 0.5
            if not record["grad_parameters"] or not record["nonzero_grad_parameters"]:
                raise AssertionError(f"new block has no nonzero gradient at step {state.global_step + 1}: {record}")
        self.gradient_steps.append({"step": int(state.global_step + 1), "blocks": per_block})
        # Make the first real model step observable to the coordinator so its
        # cold-build permit can be released without waiting for all training.
        partial = {"observed_optimizer_step": int(state.global_step + 1),
                   "gradient_steps": self.gradient_steps}
        temporary = self.metrics_path.with_suffix(self.metrics_path.suffix + ".partial.tmp")
        temporary.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(partial, indent=2) + "\n")
        temporary.replace(self.metrics_path.with_suffix(self.metrics_path.suffix + ".partial"))

    def on_train_end(self, args, state, control, **kwargs):
        model = self.trainer.model
        updated = {index: {"parameters": 0, "changed_parameters": 0, "max_abs_delta": 0.0,
                           "delta_l2": 0.0} for index in self.NEW_BLOCKS}
        current = dict(model.named_parameters())
        old_changed = []
        for name, before_hash in self.old_hashes.items():
            after_hash = hashlib.sha256(
                current[name].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            if after_hash != before_hash:
                old_changed.append(name)
        if old_changed:
            raise AssertionError(f"frozen original block weights changed: {old_changed[:20]}")
        for name, before in self.initial.items():
            index = int(re.search(r"(?:^|\.)layers\.(\d+)\.", name).group(1))
            after = current[name].detach().cpu()
            delta = (after - before).abs()
            record = updated[index]
            maximum = float(delta.max().item())
            record["parameters"] += 1
            record["changed_parameters"] += int(maximum > 0)
            record["max_abs_delta"] = max(record["max_abs_delta"], maximum)
            record["delta_l2"] += float(delta.float().norm().item()) ** 2
        for record in updated.values():
            record["delta_l2"] = record["delta_l2"] ** 0.5
            if not record["changed_parameters"]:
                raise AssertionError(f"new block did not update: {record}")
        result = {
            "requested_steps": 3,
            "completed_steps": int(state.global_step),
            "expanded_layer_count": 26,
            "added_block_indices": sorted(self.NEW_BLOCKS),
            "old_block_trainable_parameters": 0,
            "old_block_parameter_hashes": len(self.old_hashes),
            "old_block_changed_parameters": len(old_changed),
            "new_block_trainable_parameters": len(self.initial),
            "gradient_steps": self.gradient_steps,
            "updates": updated,
        }
        if result["completed_steps"] != 3 or len(self.gradient_steps) != 3:
            raise AssertionError(f"expected exactly three optimizer steps: {result}")
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.metrics_path.with_suffix(self.metrics_path.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(self.metrics_path)


callbacks_map["cuda33_llamapro_probe"] = Cuda33LLaMAProProbe
