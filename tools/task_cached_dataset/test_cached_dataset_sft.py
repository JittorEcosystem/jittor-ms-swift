"""CUDA-19 bounded integration acceptance for exported cached-dataset SFT.

This is a task-local test, not an upstream ms-swift test node.  It calls the
public ``swift.sft_main`` entry point with the cache exported by the unchanged
upstream ``test_export_cached_dataset`` node.  A separately loaded audit
plugin verifies that Swift's cached-dataset branch supplies the training data
and records CUDA loss/update evidence.
"""

import json
import math
import os
from pathlib import Path

from swift import sft_main


def test_sft_consumes_exported_cached_dataset_and_saves_adapter():
    model = os.environ["CUDA19_MODEL_DIR"]
    cache = os.environ["CUDA19_CACHE_TRAIN"]
    output = Path(os.environ["CUDA19_TEST_OUTPUT_DIR"]).resolve()
    audit_plugin = os.environ["CUDA19_AUDIT_PLUGIN"]
    expected_steps = int(os.environ.get("CUDA19_MAX_STEPS", "2"))
    expected_samples = int(os.environ.get("CUDA19_EXPECTED_SAMPLE_COUNT", "4"))

    assert Path(model, "config.json").is_file()
    assert Path(cache, "state.json").is_file() or Path(cache, "dataset_info.json").is_file()
    assert Path(audit_plugin).is_file()

    # Preserve the previously accepted two-step LoRA configuration and local
    # model/cache assets.  Enable final-step checkpointing for this test so it
    # also verifies Swift's normal save path.
    sft_main([
        "--model", model,
        "--cached_dataset", cache,
        "--attn_impl", "sdpa",
        "--torch_dtype", "float32",
        "--fp16", "false",
        "--bf16", "false",
        "--gradient_checkpointing", "false",
        "--optim", "adamw_torch",
        "--tuner_type", "lora",
        "--target_modules", "q_proj", "k_proj", "v_proj", "o_proj",
        "--lora_rank", "4",
        "--learning_rate", "1e-4",
        "--max_steps", str(expected_steps),
        "--logging_steps", "1",
        "--save_strategy", "steps",
        "--save_steps", str(expected_steps),
        "--save_total_limit", "1",
        "--report_to", "none",
        "--output_dir", str(output),
        "--external_plugins", audit_plugin,
        "--callbacks", "cuda19_cache_audit",
    ])

    dataset_receipt = json.loads(Path(os.environ["CUDA19_DATASET_RECEIPT"]).read_text())
    train_receipt = json.loads(Path(os.environ["CUDA19_TRAIN_RECEIPT"]).read_text())

    assert dataset_receipt["cache_branch_called"] is True
    assert dataset_receipt["cached_dataset_paths"] == [str(Path(cache).resolve())]
    assert dataset_receipt["sample_count"] == expected_samples
    assert dataset_receipt["tokenized_dataset_type"] == "LazyLLMDataset"
    assert len(dataset_receipt["samples"]) == expected_samples
    assert all(row["supervised_tokens"] > 0 for row in dataset_receipt["samples"])

    assert train_receipt["callback_loaded"] is True
    assert train_receipt["device"].startswith("cuda")
    assert train_receipt["global_step"] == expected_steps
    assert train_receipt["optimizer_steps"][-1] == expected_steps
    assert train_receipt["losses"]
    assert all(math.isfinite(row["loss"]) for row in train_receipt["losses"])
    assert train_receipt["changed_trainable_tensors"]
    assert all(row["changed_tensors"] for row in train_receipt["step_parameter_changes"])

    checkpoints = sorted(output.glob("**/checkpoint-" + str(expected_steps)))
    assert checkpoints, f"no final-step checkpoint under {output}"
    saved_adapter_weights = [
        path for checkpoint in checkpoints
        for pattern in ("adapter_model.safetensors", "adapter_model.bin")
        for path in checkpoint.rglob(pattern)
        if path.is_file() and path.stat().st_size > 0
    ]
    assert saved_adapter_weights, f"no non-empty saved adapter weights under {checkpoints}"
    assert any(path.with_name("adapter_config.json").is_file() for path in saved_adapter_weights)
