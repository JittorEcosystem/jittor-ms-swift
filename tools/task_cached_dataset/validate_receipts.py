"""Fail-closed checks for CUDA-19 cached export and public SFT receipts."""

import json
import os
from pathlib import Path


def read(name):
    with Path(os.environ[name]).open() as stream:
        return json.load(stream)


dataset = read("CUDA19_DATASET_RECEIPT")
training = read("CUDA19_TRAIN_RECEIPT")
expected = int(os.environ["CUDA19_EXPECTED_SAMPLE_COUNT"])
steps = int(os.environ["CUDA19_MAX_STEPS"])

assert dataset["cache_branch_called"] is True
assert dataset["sample_count"] == expected
assert len(dataset["samples"]) == expected
assert training["callback_loaded"] is True
assert training["device"].startswith("cuda")
assert training["global_step"] == steps
assert training["optimizer_steps"][-1] == steps
assert training["changed_trainable_tensors"]
assert training["losses"] and all(row["loss"] == row["loss"] for row in training["losses"])
print(json.dumps({
    "cache_branch_called": dataset["cache_branch_called"],
    "cached_sample_count": dataset["sample_count"],
    "trained_device": training["device"],
    "global_step": training["global_step"],
    "logged_losses": training["losses"],
    "changed_trainable_tensor_count": len(training["changed_trainable_tensors"]),
}, sort_keys=True))
