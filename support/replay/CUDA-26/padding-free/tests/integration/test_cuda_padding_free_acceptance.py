"""Task-specific acceptance for flattened packed inputs and segmented attention."""

import os
import sys

import pytest

from _cuda26_packing_runtime import run_sft


def test_qwen2_sft_padding_free_cuda(monkeypatch, tmp_path):
    required = ("CUDA26_REPO_ROOT", "CUDA26_MODEL_DIR", "CUDA26_DATASET", "CUDA26_CHECKPOINT",
                "CUDA26_SWIFT_SOURCE", "CUDA26_RECEIPT", "CUDA26_EXPECTED_REPO_COMMIT")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        pytest.skip(f"CUDA-26 task assets/runtime are not provisioned: {missing}")

    observed = {"batches": [], "segments": [], "attention_devices": []}

    def install_observers(monkeypatch):
        from swift.template.base import Template

        original_collator = Template.data_collator

        def collator(template, batch, **kwargs):
            result = original_collator(template, batch, **kwargs)
            if template.packing and template.padding_free:
                observed["batches"].append(result)
            return result

        monkeypatch.setattr(Template, "data_collator", collator)

        import flash_attn
        original_varlen = flash_attn.flash_attn_varlen_func

        def varlen(*args, **kwargs):
            cu_seqlens = kwargs.get("cu_seqlens_q", args[3] if len(args) > 3 else None)
            if cu_seqlens is not None:
                values = cu_seqlens.tolist() if hasattr(cu_seqlens, "tolist") else list(cu_seqlens)
                observed["segments"].append([int(value) for value in values])
                observed["attention_devices"].append(str(getattr(args[0], "device", "unknown")))
            return original_varlen(*args, **kwargs)

        monkeypatch.setattr(flash_attn, "flash_attn_varlen_func", varlen)
        # Swift/Transformers may already hold a direct import of the same function.
        for module in list(sys.modules.values()):
            if module is not None and getattr(module, "flash_attn_varlen_func", None) is original_varlen:
                monkeypatch.setattr(module, "flash_attn_varlen_func", varlen)

    install_observers.evidence = {}

    def save_evidence():
        batches = observed["batches"]
        assert batches, "trainer did not collate a packed padding-free batch"
        batch = batches[0]
        assert len(batch["input_ids"]) == len(batch["labels"]) == len(batch["position_ids"]) == 1
        positions = batch["position_ids"][0]
        positions = positions.tolist() if hasattr(positions, "tolist") else positions
        while positions and isinstance(positions[0], list):
            positions = positions[0]
        resets = [index for index, value in enumerate(positions) if int(value) == 0]
        assert len(resets) >= 2, f"expected multiple position resets, found {resets}"
        labels = batch["labels"][0]
        labels = labels.tolist() if hasattr(labels, "tolist") else labels
        while labels and isinstance(labels[0], list):
            labels = labels[0]
        assert -100 in labels, "padding-free packed labels lost the ignore mask"
        assert observed["segments"], "no flash_attn_varlen_func call was observed"
        segment = observed["segments"][0]
        assert len(segment) >= 3 and segment[0] == 0 and segment[-1] == len(positions)
        assert all(left < right for left, right in zip(segment, segment[1:]))
        assert observed["attention_devices"] and observed["attention_devices"][0].startswith("cuda")
        install_observers.evidence.update({"position_reset_offsets": resets,
                                           "attention_cu_seqlens": observed["segments"],
                                           "attention_devices": observed["attention_devices"],
                                           "collated_batch_count": len(batches)})

    install_observers.after_sft = save_evidence
    run_sft(monkeypatch, tmp_path / "output", install_observers)
