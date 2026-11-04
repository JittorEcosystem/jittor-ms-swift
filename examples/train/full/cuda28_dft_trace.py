"""Diagnostic-only trace for the public DFT loss dispatch; preserves the callable."""

import json
import os
import threading
import time


def _install_dft_trace():
    destination = os.environ.get("CUDA28_DFT_TRACE")
    if not destination:
        return

    from swift.trainers import Seq2SeqTrainer, utils

    original = utils.per_token_loss_func
    original_compute_loss = Seq2SeqTrainer.compute_loss
    lock = threading.Lock()

    def record(event):
        with lock, open(destination, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")

    def traced(outputs, labels, *args, **kwargs):
        enabled = kwargs.get("enable_dft_loss", False)
        result = original(outputs, labels, *args, **kwargs)
        event = {
            "event": "public_per_token_loss_func_return",
            "phase": os.environ.get("CUDA28_DFT_PHASE", "unknown"),
            "enable_dft_loss": bool(enabled),
            "dft_branch_entered": bool(enabled),
            "logits_shape": list(outputs.logits.shape),
            "labels_shape": list(labels.shape),
            "loss_shape": list(result.shape),
            "time_ns": time.time_ns(),
        }
        record(event)
        return result

    def traced_compute_loss(self, model, inputs, *args, **kwargs):
        result = original_compute_loss(self, model, inputs, *args, **kwargs)
        record({
            "event": "public_seq2seq_compute_loss_return",
            "phase": os.environ.get("CUDA28_DFT_PHASE", "unknown"),
            "enable_dft_loss": bool(getattr(self.args, "enable_dft_loss", False)),
            "time_ns": time.time_ns(),
        })
        return result

    traced_compute_loss.__wrapped__ = original_compute_loss

    # Patch both the helper module and the exact global referenced by the
    # public trainer's compute_loss implementation.
    utils.per_token_loss_func = traced
    original_compute_loss.__globals__["per_token_loss_func"] = traced
    Seq2SeqTrainer.compute_loss = traced_compute_loss
    record({
        "event": "public_dft_trace_installed",
        "phase": os.environ.get("CUDA28_DFT_PHASE", "unknown"),
        "time_ns": time.time_ns(),
    })


_install_dft_trace()
