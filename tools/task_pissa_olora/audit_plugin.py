"""Task-local numerical and optimizer audit for public PiSSA/OLoRA SFT."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from swift.callbacks import TrainerCallback, callbacks_map
from transformers import AutoModelForCausalLM


class InitAdapterAudit(TrainerCallback):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.trainer = trainer
        self.algorithm = os.environ["C29_ALGORITHM"]
        self.root = Path(os.environ["C29_EVIDENCE"])
        self.root.mkdir(parents=True, exist_ok=False)
        self.model = None
        self.reference = None
        self.trainable_names = None
        self.before = None
        self.probe_arrays = None
        self.events = []
        self.step_updates = 0
        self.checked_initial = False

    @staticmethod
    def _array(tensor):
        return tensor.detach().float().cpu().numpy().copy()

    def _save_probe_logits(self, name, logits):
        arr = self._array(logits)
        if not np.isfinite(arr).all():
            raise RuntimeError(f"{name} logits contain NaN/Inf")
        path = self.root / f"{name}-logits.npz"
        np.savez_compressed(path, logits=arr)

    def _check_initialization(self, inputs):
        if self.checked_initial:
            return
        keys = ("input_ids", "attention_mask", "position_ids")
        model_inputs = {k: inputs[k] for k in keys if k in inputs}
        if "input_ids" not in model_inputs:
            raise RuntimeError("first SFT batch has no input_ids")
        self.probe_arrays = {k: self._array(v) for k, v in model_inputs.items()}
        np.savez_compressed(self.root / "probe-inputs.npz", **self.probe_arrays)

        was_training = self.model.training
        self.model.eval()
        self.reference.eval()
        try:
            with torch.no_grad():
                actual = self.model(**model_inputs).logits
                reference_inputs = {k: v.detach().to("cuda") for k, v in model_inputs.items()}
                expected = self.reference(**reference_inputs).logits
                actual_cpu = actual.detach().float().cpu()
                expected_cpu = expected.detach().float().cpu()
                diff = torch.abs(actual_cpu - expected_cpu)
                max_abs = float(diff.max().item())
                ref_rms = float(torch.sqrt(torch.mean(expected_cpu * expected_cpu)).item())
                rel_rms = max_abs / max(ref_rms, 1e-12)
                if not torch.isfinite(actual_cpu).all() or not torch.isfinite(expected_cpu).all():
                    raise RuntimeError("initial output contains NaN/Inf")
                if max_abs > 1e-3:
                    raise RuntimeError(f"{self.algorithm} did not preserve initial output: max_abs={max_abs}")
                self._save_probe_logits("initial", actual_cpu)
                self._save_probe_logits("reference", expected_cpu)

            base_modules = dict(self.reference.named_modules())
            recon = []
            for module_name, module in self.model.named_modules():
                if not (hasattr(module, "lora_A") and hasattr(module, "lora_B") and hasattr(module, "base_layer")):
                    continue
                adapter = "default"
                if adapter not in module.lora_A or adapter not in module.lora_B:
                    continue
                # PEFT wraps the causal LM as base_model.model.<original model>.
                # For Qwen2 this produces base_model.model.model.layers.*, while
                # the clean AutoModel names the same module model.layers.*.
                source_candidates = (
                    module_name.removeprefix("base_model.model."),
                    module_name.removeprefix("base_model."),
                )
                source_name = next((name for name in source_candidates if name in base_modules), None)
                source = base_modules.get(source_name) if source_name is not None else None
                if source is None or not hasattr(source, "weight"):
                    raise RuntimeError(f"cannot map adapted layer to clean base: {module_name}")
                a = module.lora_A[adapter].weight.detach().float()
                b = module.lora_B[adapter].weight.detach().float()
                reconstructed = module.base_layer.weight.detach().float() + module.scaling[adapter] * (b @ a)
                reference_weight = source.weight.detach().float()
                err = float(torch.abs(reconstructed - reference_weight).max().item())
                recon.append({"module": module_name, "max_abs_weight_error": err})
            if not recon:
                raise RuntimeError("no public LoRA factorized layers found")
            max_weight_error = max(item["max_abs_weight_error"] for item in recon)
            if max_weight_error > 1e-3:
                raise RuntimeError(f"factorization reconstruction failed: max_abs={max_weight_error}")
            self.events.append({
                "event": "public_init_check",
                "algorithm": self.algorithm,
                "factorized_module_count": len(recon),
                "max_abs_weight_reconstruction_error": max_weight_error,
                "max_abs_initial_logit_error": max_abs,
                "relative_rms_initial_logit_error": rel_rms,
                "initial_output_preserved": True,
                "factorization_reconstructed": True,
            })
        finally:
            if was_training:
                self.model.train()
        del self.reference
        self.reference = None
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.checked_initial = True

    def on_train_begin(self, args, state, control, **kwargs):
        self.model = kwargs["model"]
        trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.trainable_names = tuple(n for n, _ in trainable)
        if not self.trainable_names or not any("lora_A" in n for n in self.trainable_names) or not any("lora_B" in n for n in self.trainable_names):
            raise RuntimeError("expected trainable public LoRA A/B factors are absent")
        if any(not np.isfinite(self._array(p)).all() for _, p in trainable):
            raise RuntimeError("non-finite trainable initialization")
        if any("lora_" not in n.lower() for n in self.trainable_names):
            raise RuntimeError("non-adapter parameters are unexpectedly trainable")
        init_mode = str(getattr(self.model.peft_config.get("default"), "init_lora_weights", ""))
        if self.algorithm not in init_mode.lower():
            raise RuntimeError(f"public initializer mismatch: expected {self.algorithm}, got {init_mode}")
        initial_factor_norms = {
            n: float(np.linalg.norm(self._array(p).ravel()))
            for n, p in trainable if "lora_A" in n or "lora_B" in n
        }
        if not initial_factor_norms or not any(v > 0 for v in initial_factor_norms.values()):
            raise RuntimeError("public initializer produced zero LoRA factors")
        self.events.append({
            "event": "initial_parameters",
            "public_init_lora_weights": init_mode,
            "initial_factor_l2": initial_factor_norms,
            "step": int(state.global_step),
            "trainable_parameter_count": len(trainable),
            "lora_a_count": sum("lora_A" in n for n in self.trainable_names),
            "lora_b_count": sum("lora_B" in n for n in self.trainable_names),
            "trainable_names": list(self.trainable_names),
        })
        self.reference = AutoModelForCausalLM.from_pretrained(
            os.environ["C29_MODEL"], torch_dtype=torch.float32, local_files_only=True
        ).to("cuda")
        self.reference.eval()
        original = self.trainer.compute_loss

        def observed_compute_loss(model, inputs, *args, **kwargs):
            self._check_initialization(inputs)
            return original(model, inputs, *args, **kwargs)

        self.trainer.compute_loss = observed_compute_loss

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        grads = {}
        before = {}
        for name, param in self.model.named_parameters():
            if name not in self.trainable_names:
                continue
            if param.grad is None:
                raise RuntimeError(f"missing trainable gradient: {name}")
            grad = self._array(param.grad)
            if not np.isfinite(grad).all():
                raise RuntimeError(f"non-finite gradient: {name}")
            grads[name] = {
                "l2": float(np.linalg.norm(grad.ravel())),
                "max_abs": float(np.max(np.abs(grad))),
                "nonzero": int(np.count_nonzero(grad)),
            }
            before[name] = param.detach().clone()
        if not grads or not any(v["nonzero"] for v in grads.values()):
            raise RuntimeError("all public adapter gradients are zero")
        self.before = before
        self.events.append({"event": "gradients", "step": int(state.global_step), "parameters": grads})

    def on_optimizer_step(self, args, state, control, **kwargs):
        if not self.before:
            raise RuntimeError("optimizer step without captured gradients")
        updated = {}
        params = dict(self.model.named_parameters())
        for name, before in self.before.items():
            delta = self._array(params[name] - before)
            updated[name] = {
                "l2": float(np.linalg.norm(delta.ravel())),
                "max_abs": float(np.max(np.abs(delta))),
                "nonzero": int(np.count_nonzero(delta)),
            }
        changed = sum(v["nonzero"] > 0 for v in updated.values())
        if changed == 0:
            raise RuntimeError("optimizer did not update any trainable adapter parameter")
        self.step_updates += 1
        self.events.append({"event": "parameter_updates", "step": int(state.global_step), "changed_parameters": changed, "parameters": updated})
        if self.step_updates == 1:
            marker = Path(os.environ["C29_ROOT"]) / f"jit-warm-{self.algorithm}.json"
            marker.write_text(json.dumps({"algorithm": self.algorithm, "global_step": int(state.global_step), "status": "first-real-optimizer-update-complete"}) + "\n")
        self.before = None

    def on_train_end(self, args, state, control, **kwargs):
        if not self.checked_initial:
            raise RuntimeError("initial factorization/output check did not run")
        if int(state.global_step) != 3 or self.step_updates != 3:
            raise RuntimeError(f"expected exactly 3 optimizer updates, got global_step={state.global_step}, updates={self.step_updates}")
        if self.probe_arrays is None:
            raise RuntimeError("probe inputs are missing")
        model_inputs = {k: torch.tensor(v, device="cuda") for k, v in self.probe_arrays.items()}
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            final_logits = self.model(**model_inputs).logits
        self._save_probe_logits("final", final_logits)
        if was_training:
            self.model.train()
        self.events.append({"event": "train_complete", "global_step": int(state.global_step), "optimizer_updates": self.step_updates})
        (self.root / "events.json").write_text(json.dumps(self.events, indent=2, allow_nan=False) + "\n")


if "c29_init_adapter_audit" in callbacks_map:
    raise RuntimeError("callback registry collision: c29_init_adapter_audit")
callbacks_map["c29_init_adapter_audit"] = InitAdapterAudit
