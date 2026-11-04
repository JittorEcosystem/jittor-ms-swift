"""CUDA-30 regression adapted from pinned test_full_sft_minimal.

Unlike that upstream case, this task-specific test uses the already cached
Qwen2-0.5B/data inputs and selects one of the public Muon optimizers. It keeps
the upstream full-SFT/checkpoint assertion and additionally verifies the
optimizer's three-step route, backend fallback counter, and MuonClip QK path.
Run only on an allocated Slurm CUDA node through run_optimizer.sh.
"""
import json
import os
from pathlib import Path
import sys

import pytest


TASK_TOOLS = Path(__file__).resolve().parent
if str(TASK_TOOLS) not in sys.path:
    sys.path.insert(0, str(TASK_TOOLS))


@pytest.mark.parametrize("algorithm", ["muon", "muonclip"])
def test_public_optimizer_sft(algorithm, tmp_path, monkeypatch):
    required = ("CUDA30_MODEL", "CUDA30_DATA", "CUDA30_MOONLIGHT_EXAMPLES")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        pytest.fail("Missing CUDA-30 Slurm input paths: " + ", ".join(missing))

    run_dir = tmp_path / algorithm
    output_dir = run_dir / "output"
    report_path = run_dir / "runtime-report.json"
    output_dir.mkdir(parents=True)
    monkeypatch.setenv("CUDA30_OUTPUT_DIR", str(output_dir))
    monkeypatch.setenv("CUDA30_OPTIMIZER", algorithm)

    argv = [
        str(TASK_TOOLS / "run_public_sft.py"),
        "--runtime-report", str(report_path), "--",
        "--model", os.environ["CUDA30_MODEL"],
        "--dataset", os.environ["CUDA30_DATA"],
        "--tuner_type", "full",
        "--torch_dtype", "float32", "--fp16", "false", "--bf16", "false",
        "--max_length", "64", "--max_steps", "3",
        "--per_device_train_batch_size", "1", "--gradient_accumulation_steps", "1",
        "--learning_rate", "1e-4", "--weight_decay", "0.01",
        "--lr_scheduler_type", "constant", "--warmup_ratio", "0",
        "--dataset_shuffle", "false", "--train_dataloader_shuffle", "false",
        "--dataset_num_proc", "1", "--dataloader_num_workers", "0",
        "--gradient_checkpointing", "false", "--seed", "0", "--data_seed", "0",
        "--split_dataset_ratio", "0", "--save_strategy", "steps", "--save_steps", "3",
        "--save_only_model", "true", "--save_total_limit", "2", "--logging_steps", "1",
        "--report_to", "none", "--output_dir", str(output_dir),
        "--optimizer", algorithm,
    ]
    if algorithm == "muon":
        argv += ["--local_repo_path", str(Path(os.environ["CUDA30_MOONLIGHT_EXAMPLES"]).resolve().parent)]
    else:
        argv += ["--optim_args", "qk_clip_tau=1.0,qk_clip_enabled=true"]

    from run_public_sft import main

    previous_argv = sys.argv
    try:
        sys.argv = argv
        main()
    finally:
        sys.argv = previous_argv

    assert report_path.is_file()
    report = json.loads(report_path.read_text())
    assert report["status"] == "passed"
    assert report["optimizer_step_calls"] == 3
    assert report["global_step"] == 3
    assert report["fallback_before"] == report["fallback_after"] == 0
    assert report["checkpoint_files"]
    assert all(Path(path).is_file() for path in report["checkpoint_files"])
    if algorithm == "muonclip":
        assert report["qk_clip_branch_hits"] > 0

