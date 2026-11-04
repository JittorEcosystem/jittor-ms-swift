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
    lock = threading.Lock()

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
        with lock, open(destination, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
        return result

    # Patch both the helper module and the exact global referenced by the
    # public trainer's compute_loss implementation.
    utils.per_token_loss_func = traced
    Seq2SeqTrainer.compute_loss.__globals__["per_token_loss_func"] = traced


_install_dft_trace()
