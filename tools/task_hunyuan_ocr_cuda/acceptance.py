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

    def on_pre_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        if state.global_step < 3:
            print("HUNYUAN_OPTIMIZER_BEFORE", state.global_step,
                  [group["lr"] for group in optimizer.param_groups], flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 3:
            changed = sum(
                bool((p.detach().float().cpu().numpy() != self.initial[name]).any())
                for name, p in self.model.named_parameters() if name in self.initial
            )
            print("HUNYUAN_WARMUP_UPDATE", changed, flush=True)
            assert changed > 0, "no LoRA update after nonzero learning rate"

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "grad_norm" in logs:
            norm = float(logs["grad_norm"])
            assert math.isfinite(norm) and norm > 0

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
        out = Path(os.environ["HUNYUAN_RUNTIME_RECEIPT"])
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temporary.replace(out)


def audited_init(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    self.add_callback(RuntimeAudit(self.model))


Seq2SeqTrainer.__init__ = audited_init

import jittor as jt
jt.flags.use_parallel_op_compiler = 6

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
        raise TypeError(f"Unexpected Hunyuan-OCR prefetch dataset {type(dataset)!r}")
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
    print("HUNYUAN_RAW_PREFETCH", type(dataset).__name__, len(dataset), flush=True)


_audit_init = Seq2SeqTrainer.__init__


def prefetch_init(self, *args, **kwargs):
    _audit_init(self, *args, **kwargs)
    configure_raw_prefetch(self.train_dataset)
    configure_raw_prefetch(self.eval_dataset)


Seq2SeqTrainer.__init__ = prefetch_init

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen_vision_attention import install
install()
