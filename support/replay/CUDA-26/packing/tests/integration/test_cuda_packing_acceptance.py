"""Task-specific acceptance for the public packed-SFT path."""

import os
from pathlib import Path

import pytest

from _cuda26_packing_runtime import run_sft


def test_qwen2_sft_packing_cuda(monkeypatch, tmp_path):
    required = ("CUDA26_REPO_ROOT", "CUDA26_MODEL_DIR", "CUDA26_DATASET", "CUDA26_CHECKPOINT",
                "CUDA26_SWIFT_SOURCE", "CUDA26_RECEIPT", "CUDA26_EXPECTED_REPO_COMMIT")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        pytest.skip(f"CUDA-26 task assets/runtime are not provisioned: {missing}")

    observed = {"bins": None, "collated": []}

    def install_observers(monkeypatch):
        from swift.pipelines.train import sft as sft_pipeline
        from swift.template.base import Template

        original_dataset = sft_pipeline.PackingDataset

        class ObservedPackingDataset(original_dataset):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                observed["bins"] = {
                    "indices": [list(indices) for indices in self.packed_idx],
                    "lengths": list(self.packed_length),
                }

        monkeypatch.setattr(sft_pipeline, "PackingDataset", ObservedPackingDataset)
        original_collator = Template.data_collator

        def collator(template, batch, **kwargs):
            result = original_collator(template, batch, **kwargs)
            if template.packing:
                observed["collated"].append(result)
            return result

        monkeypatch.setattr(Template, "data_collator", collator)

    install_observers.evidence = {}

    def save_evidence():
        bins = observed["bins"]
        assert bins is not None and len(bins["indices"]) == len(bins["lengths"]) == 2
        assert sorted(index for group in bins["indices"] for index in group) == [0, 1, 2, 3]
        assert all(length <= 64 for length in bins["lengths"])
        assert observed["collated"], "the trainer did not consume a packed batch"
        batch = observed["collated"][0]
        assert len(batch["input_ids"]) == len(batch["labels"]) == 1
        labels = batch["labels"][0]
        labels = labels.tolist() if hasattr(labels, "tolist") else labels
        while labels and isinstance(labels[0], list):
            labels = labels[0]
        assert -100 in labels, "packed SFT batch lost its ignored-label mask"
        install_observers.evidence.update({"packed_bins": bins,
                                           "collated_batch_count": len(observed["collated"])})

    install_observers.after_sft = save_evidence

    run_sft(monkeypatch, "packing", tmp_path / "output", install_observers)
