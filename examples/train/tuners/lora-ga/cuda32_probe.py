"""Task-local observers for the pinned public Swift LoRA-GA route."""
import json
import os
import sys
from pathlib import Path

from swift.callbacks.mapping import callbacks_map
from transformers import TrainerCallback

import lora_ga.entrypoint as loraga_entrypoint
import lora_ga.lora_ga_utils.lora_ga_utils as loraga_utils
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cuda32_loraga_compat import svd_lowrank_torch_contract


# Preserve the torch.svd_lowrank contract used by public LoRA-GA.
torch.svd_lowrank = svd_lowrank_torch_contract


_AUDIT = Path(os.environ["CUDA32_AUDIT"])
_estimated_gradients = []
_initialized_layers = []


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _tensor_summary(tensor):
    value = tensor.detach().float()
    import torch
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "finite": bool(torch.isfinite(value).all().item()),
        "nonzero": int((value != 0).sum().item()),
        "norm_l2": float(value.norm().item()),
    }


# Observe the actual retained-row gradients returned to LoRA-GA; preserve the
# original estimator and pass its exact result back to upstream initialization.
_estimate_gradient = loraga_entrypoint.estimate_gradient


def _get_record_weight_gradient_hook(model, record_dict):
    """Keep weight gradients separate from bias gradients sharing a layer key."""
    def record_gradient_hook(grad):
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad or parameter.grad is None:
                continue
            if name.endswith(".weight"):
                if name not in record_dict:
                    record_dict[name] = parameter.grad.cpu()
                else:
                    record_dict[name] += parameter.grad.cpu()
            parameter.grad = None
        return grad
    return record_gradient_hook


loraga_utils.get_record_gradient_hook = _get_record_weight_gradient_hook


def _estimate_gradient_observed(*args, **kwargs):
    named_grad = _estimate_gradient(*args, **kwargs)
    summaries = {}
    for name, gradient in named_grad.items():
        summary = _tensor_summary(gradient)
        summaries[name] = summary
    if not summaries or any(not item["finite"] for item in summaries.values()):
        raise AssertionError("LoRA-GA produced no finite estimated gradients")
    if not any(item["nonzero"] > 0 for item in summaries.values()):
        raise AssertionError("LoRA-GA estimated gradients are all zero")
    _estimated_gradients.append({"module_count": len(summaries), "modules": summaries})
    _atomic_json(_AUDIT, {"gradient_estimation": _estimated_gradients,
                          "initialized_layers": _initialized_layers})
    return named_grad


loraga_entrypoint.estimate_gradient = _estimate_gradient_observed

_get_lora_ga_model = loraga_entrypoint.get_lora_ga_model


class _SelectionCompatibleDataset:
    """Expose the map-style ``select`` method expected by public LoRA-GA."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]

    def select(self, indices):
        from torch.utils.data import Subset
        return Subset(self.dataset, list(indices))


def _get_lora_ga_model_observed(model, *args, **kwargs):
    for name, module in model.named_modules():
        if hasattr(module, "weight") and module.__class__.__name__ == "Linear":
            module._cuda32_loraga_module_name = name
    if len(args) >= 2:
        args = list(args)
        if not callable(getattr(args[1], "select", None)):
            args[1] = _SelectionCompatibleDataset(args[1])
        args = tuple(args)
    elif "dataset" in kwargs and not callable(getattr(kwargs["dataset"], "select", None)):
        kwargs["dataset"] = _SelectionCompatibleDataset(kwargs["dataset"])
    return _get_lora_ga_model(model, *args, **kwargs)


loraga_entrypoint.get_lora_ga_model = _get_lora_ga_model_observed


# Capture per-module gradient provenance and the LoRA-GA factor/base-weight
# relation while preserving the public initializer's exact computation.
_initialize_layer = loraga_entrypoint.lora_ga_layer_init


def _initialize_layer_observed(layer, adapter_name):
    base_weight = layer.get_base_layer().weight
    before = base_weight.detach().float().clone()
    gradient = layer.kwargs.get("grad")
    if gradient is None:
        raise AssertionError("LoRA-GA layer initialization did not receive an estimated gradient")
    if len(gradient.shape) != 2:
        name = getattr(layer.get_base_layer(), "_cuda32_loraga_module_name", "unknown")
        raise AssertionError(f"expected a matrix weight gradient for {name}, got shape {tuple(gradient.shape)}")
    _initialize_layer(layer, adapter_name)
    adapter_a = layer.lora_A[adapter_name].weight
    adapter_b = layer.lora_B[adapter_name].weight
    delta = before - layer.get_base_layer().weight.detach().float()
    expected = (adapter_b.detach().float() @ adapter_a.detach().float()) * layer.scaling[adapter_name]
    residual = (delta - expected).abs()
    record = {
        "module": getattr(layer.get_base_layer(), "_cuda32_loraga_module_name", "unknown"),
        "gradient": None if gradient is None else _tensor_summary(gradient),
        "lora_A": _tensor_summary(adapter_a),
        "lora_B": _tensor_summary(adapter_b),
        "base_delta_max_abs": float(delta.abs().max().item()),
        "factor_reconstruction_max_abs_error": float(residual.max().item()),
    }
    if record["lora_A"]["nonzero"] == 0 or record["lora_B"]["nonzero"] == 0:
        raise AssertionError("LoRA-GA factors must both be gradient-initialized and nonzero")
    if not all(record[key]["finite"] for key in ("gradient", "lora_A", "lora_B")):
        raise AssertionError("LoRA-GA initialization produced nonfinite tensors")
    _initialized_layers.append(record)
    if len(_initialized_layers) % 16 == 0:
        _atomic_json(_AUDIT, {"gradient_estimation": _estimated_gradients,
                              "initialized_layers": _initialized_layers})


loraga_entrypoint.lora_ga_layer_init = _initialize_layer_observed


# LoRA-GA 0.1 replaces PEFT's tuner mapping in peft.mapping at context entry.
# PEFT 0.17.1's PeftModel imported that mapping by value, so synchronize its
# module-level alias while the upstream context is active.
_context_enter = loraga_entrypoint.LoraGAContext.__enter__
_context_exit = loraga_entrypoint.LoraGAContext.__exit__


def _context_enter_compat(self):
    result = _context_enter(self)
    import peft.peft_model as peft_model
    peft_model.PEFT_TYPE_TO_TUNER_MAPPING_origin = peft_model.PEFT_TYPE_TO_TUNER_MAPPING
    peft_model.PEFT_TYPE_TO_TUNER_MAPPING = loraga_entrypoint.PEFT_TYPE_TO_TUNER_MAPPING
    return result


def _context_exit_compat(self, exc_type, exc_value, traceback):
    import peft.peft_model as peft_model
    try:
        return _context_exit(self, exc_type, exc_value, traceback)
    finally:
        peft_model.PEFT_TYPE_TO_TUNER_MAPPING = peft_model.PEFT_TYPE_TO_TUNER_MAPPING_origin
        del peft_model.PEFT_TYPE_TO_TUNER_MAPPING_origin


loraga_entrypoint.LoraGAContext.__enter__ = _context_enter_compat
loraga_entrypoint.LoraGAContext.__exit__ = _context_exit_compat


class Cuda32LoRAGAProbe(TrainerCallback):
    def __init__(self, args, trainer):
        self.trainer = trainer
        self.initial = {}
        self.gradient_steps = []

    def on_train_begin(self, args, state, control, **kwargs):
        config = self.trainer.model.peft_config["default"]
        if config.init_lora_weights != "lora-ga":
            raise AssertionError(f"expected public LoRA-GA config, saw {config.init_lora_weights!r}")
        if not _estimated_gradients or not _initialized_layers:
            raise AssertionError("public gradient estimation/factor initialization was not observed")
        trainable = {}
        unexpected = []
        for name, parameter in self.trainer.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if "lora_A" not in name and "lora_B" not in name:
                unexpected.append(name)
            trainable[name] = parameter.detach().cpu().clone()
        if unexpected or not trainable:
            raise AssertionError(f"unexpected LoRA-GA trainable parameters: {unexpected[:10]}")
        self.initial = trainable

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        model = model or self.trainer.model
        nonzero = []
        missing = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.grad is None:
                missing.append(name)
            elif float(parameter.grad.detach().float().norm().item()) > 0:
                nonzero.append(name)
        if not nonzero:
            raise AssertionError(f"no trainable LoRA factor has gradient at update {state.global_step + 1}")
        step = {"step": int(state.global_step + 1),
                "trainable_parameter_count": len(self.initial),
                "nonzero_gradient_parameter_count": len(nonzero),
                "missing_gradient_parameters": missing[:20]}
        self.gradient_steps.append(step)

    def on_step_end(self, args, state, control, **kwargs):
        if int(state.global_step) >= 1:
            _atomic_json(_AUDIT.with_suffix(".partial.json"), {
                "first_optimizer_step_completed": int(state.global_step),
                "gradient_estimation": _estimated_gradients,
                "initialized_layer_count": len(_initialized_layers),
            })

    def on_train_end(self, args, state, control, **kwargs):
        current = dict(self.trainer.model.named_parameters())
        updates = {}
        changed = 0
        for name, before in self.initial.items():
            after = current[name].detach().cpu()
            delta = (after - before).abs()
            changed += int(float(delta.max().item()) > 0)
            updates[name] = {"max_abs_delta": float(delta.max().item()),
                             "delta_l2": float(delta.float().norm().item())}
        if int(state.global_step) != 3 or len(self.gradient_steps) != 3:
            raise AssertionError(f"expected exactly three optimizer steps, got {state.global_step}")
        if changed == 0:
            raise AssertionError("LoRA-GA parameters had no optimizer update")
        if not _estimated_gradients or not _initialized_layers:
            raise AssertionError("gradient-estimation initialization evidence is incomplete")
        _atomic_json(_AUDIT, {
            "task": "CUDA-32",
            "method": "public swift sft --init_weights lora-ga",
            "gradient_estimation": _estimated_gradients,
            "initialized_layer_count": len(_initialized_layers),
            "initialized_layer_samples": _initialized_layers[:8],
            "factor_reconstruction_max_abs_error": max(
                item["factor_reconstruction_max_abs_error"] for item in _initialized_layers),
            "requested_optimizer_steps": 3,
            "completed_optimizer_steps": int(state.global_step),
            "step_gradients": self.gradient_steps,
            "trainable_factor_count": len(self.initial),
            "changed_factor_count": changed,
            "factor_updates": updates,
            "config_init_lora_weights": "lora-ga",
            "dataset_rows_for_estimation": 4,
        })


callbacks_map["cuda32_loraga_probe"] = Cuda32LoRAGAProbe
