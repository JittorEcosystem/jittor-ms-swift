"""Observe official training and record CUDA placement, fallback and adapter updates."""

import json
import math
import os
from pathlib import Path

import torch
from swift.trainers.seq2seq_trainer import Seq2SeqTrainer
from transformers import TrainerCallback

_original_init = Seq2SeqTrainer.__init__


class RuntimeAudit(TrainerCallback):
    def __init__(self, model):
        self.model = model
        self.initial = {}

    def on_train_begin(self, args, state, control, **kwargs):
        assert torch.cuda.device_count() == 1
        assert torch.cuda.get_device_name(0).endswith("RTX 4090")
        named = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]
        assert named and all(p.is_cuda for _, p in named)
        self.initial = {name: p.detach().float().cpu().numpy().copy() for name, p in named}

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.global_step != 1 or not logs or "loss" not in logs:
            return
        loss = float(logs["loss"])
        norm = float(logs["grad_norm"])
        print("PADDLE_OFFICIAL_FIRST_UPDATE", loss, norm, flush=True)
        if not (math.isfinite(loss) and 2.3 <= loss <= 3.4 and math.isfinite(norm) and norm > 0):
            raise RuntimeError("PaddleOCR first update diverged from the PyTorch reference")

    def on_train_end(self, args, state, control, **kwargs):
        import numpy as np
        import jittor

        assert state.global_step == state.max_steps
        records = []
        for name, parameter in self.model.named_parameters():
            if name not in self.initial:
                continue
            current = parameter.detach().float().cpu().numpy()
            assert np.isfinite(current).all()
            delta = np.linalg.norm(current - self.initial[name]).item()
            assert math.isfinite(delta)
            records.append({"parameter": name, "l2_delta": delta})
        assert len(records) == len(self.initial)
        assert any(record["l2_delta"] > 0 for record in records)
        torch.cuda.synchronize()
        fallback = jittor.core.backend_fallback_count()
        assert fallback == 0
        receipt = {
            "device": torch.cuda.get_device_name(0),
            "fallback_count": fallback,
            "updates": state.global_step,
            "epoch": state.epoch,
            "parameters": records,
        }
        out = Path(os.environ["PADDLE_RUNTIME_RECEIPT"])
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temporary.replace(out)


def audited_init(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    self.add_callback(RuntimeAudit(self.model))


Seq2SeqTrainer.__init__ = audited_init


import torch
from transformers import PreTrainedModel

_original_move = PreTrainedModel._move_missing_keys_from_meta_to_device


def move_loaded_buffers(self, *args, **kwargs):
    saved = []
    for path, buffer in self.named_non_persistent_buffers():
        module_name, _, _ = path.rpartition(".")
        owner = self.get_submodule(module_name) if module_name else self
        if buffer.device.type != "meta" and getattr(owner, "_is_hf_initialized", False):
            saved.append((path, buffer))
    result = _original_move(self, *args, **kwargs)
    with torch.no_grad():
        for path, source in saved:
            target = self.get_buffer(path)
            assert source.shape == target.shape and source.dtype == target.dtype, path
            if target is not source:
                target.copy_(source)
    print("PADDLE_MATERIALIZED_BUFFERS_PRESERVED", [path for path, _ in saved], flush=True)
    return result


PreTrainedModel._move_missing_keys_from_meta_to_device = move_loaded_buffers


import jittor as jt
from transformers.models.paddleocr_vl.modeling_paddleocr_vl import PaddleOCRVisionEncoderLayer

jt.flags.use_parallel_op_compiler = 6
_original_vision = PaddleOCRVisionEncoderLayer.forward


def run_frozen_vision_layer(layer, hidden_states, *args, **kwargs):
    if hidden_states.requires_grad or any(p.requires_grad for p in layer.parameters()):
        return _original_vision(layer, hidden_states, *args, **kwargs)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        value = _original_vision(layer, hidden_states, *args, **kwargs)
        value.sync()
        return value


PaddleOCRVisionEncoderLayer.forward = run_frozen_vision_layer


_original_clip = torch.nn.utils.clip_grad_norm_
_clips = 0


def audit_clip(parameters, max_norm, *args, **kwargs):
    global _clips
    params = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    if _clips == 0:
        from jittor.compat.torch.tensor_state import latest_optimizer
        opt = latest_optimizer(jt)
        actual = [p.grad for p in params if p.grad is not None]
        print("PADDLE_PRECLIP_ROLES", len(params), len(actual),
              type(opt).__name__ if opt is not None else None, flush=True)
        visible = [g.detach().float().square().sum().item() for g in actual]
        print("PADDLE_PRECLIP_VISIBLE_NORM", math.sqrt(sum(visible)), flush=True)
        if opt is not None:
            values = [g.detach().float().square().sum().item()
                      for group in opt.param_groups for g in group.get("grads", ())
                      if g is not None]
            print("PADDLE_PRECLIP_OPTIMIZER_NORM", len(values), math.sqrt(sum(values)), flush=True)
    result = _original_clip(params, max_norm, *args, **kwargs)
    if _clips == 0:
        print("PADDLE_PRECLIP_RESULT", float(result.item()), flush=True)
    _clips += 1
    return result


torch.nn.utils.clip_grad_norm_ = audit_clip
torch.nn.utils.clip_grad.clip_grad_norm_ = audit_clip


_original_step = Seq2SeqTrainer.training_step
_steps_audited = 0


def trace_training_step(self, model, inputs, *args, **kwargs):
    global _steps_audited
    compute = self.compute_loss
    if _steps_audited == 0:
        named = [(name,p) for name,p in model.named_parameters() if p.requires_grad]
        print("PADDLE_BACKWARD_INPUT", len(named), torch.is_grad_enabled(), int(jt.flags.no_grad),
              type(self.optimizer).__name__, type(self.accelerator).__name__, flush=True)

    def materialize_loss(*call_args, **options):
        output = compute(*call_args, **options)
        loss = output[0] if isinstance(output, tuple) else output
        if _steps_audited == 0:
            print("PADDLE_LOSS_EDGE", loss.requires_grad, loss._has_gradient_edge(),
                  torch.is_grad_enabled(), int(jt.flags.no_grad), float(loss.item()), flush=True)
        return output

    self.compute_loss = materialize_loss
    try:
        result = _original_step(self, model, inputs, *args, **kwargs)
    finally:
        self.compute_loss = compute
    if _steps_audited == 0:
        count = sum(p.grad is not None for _, p in named)
        print("PADDLE_BACKWARD_OUTPUT", count, torch.is_grad_enabled(), int(jt.flags.no_grad),
              flush=True)
    _steps_audited += 1
    return result


Seq2SeqTrainer.training_step = trace_training_step


from swift.dataset.utils import LazyLLMDataset
import threading


class PrefetchedRows:
    def __init__(self, dataset, rows):
        self.dataset = dataset
        self.rows = rows

    def __getitem__(self, index):
        if index in self.rows:
            return self.rows[index]
        return self.dataset[index]

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def __len__(self):
        return len(self.dataset)


def configure_raw_prefetch(dataset):
    if dataset is None:
        return
    if isinstance(dataset, dict):
        for value in dataset.values():
            configure_raw_prefetch(value)
        return
    if not isinstance(dataset, LazyLLMDataset):
        raise TypeError(f"Unexpected PaddleOCR prefetch dataset {type(dataset)!r}")
    raw = dataset.dataset
    owner = threading.get_ident()

    def fetch(indices):
        assert threading.get_ident() != owner
        indices = tuple(indices)
        return indices, {index: raw[index] for index in indices}

    def form(batch):
        assert threading.get_ident() == owner
        indices, rows = batch
        dataset.dataset = PrefetchedRows(raw, rows)
        try:
            return [dataset[index] for index in indices]
        finally:
            dataset.dataset = raw

    dataset._jittor_prefetch_raw_batch = fetch
    dataset._jittor_form_prefetched_batch = form
    print("PADDLE_RAW_PREFETCH", type(dataset).__name__, len(dataset), flush=True)


_audit_init = Seq2SeqTrainer.__init__


def prefetch_init(self, *args, **kwargs):
    _audit_init(self, *args, **kwargs)
    configure_raw_prefetch(self.train_dataset)
    configure_raw_prefetch(self.eval_dataset)


Seq2SeqTrainer.__init__ = prefetch_init
