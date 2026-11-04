"""Task-specific CUDA regression for the public Qwen2 LLaMAPro SFT route.

This is a new downstream regression, not an unchanged upstream Swift test.
It reuses CUDA-33's already-approved local model and four-row dataset, then
checks the public three-step training and fresh-process adapter reload.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_logged(command, *, cwd: Path, env, log_path: Path) -> int:
    with log_path.open("wb") as log:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return result.returncode


def test_qwen2_llamapro_two_block_sft_and_reload():
    """Exercise two-block expansion, freezing, gradients, updates and reload."""
    root = Path(__file__).resolve().parents[1]
    example = root / "examples/train/tuners/llamapro"
    model = Path(os.environ["MODEL"]).resolve()
    dataset = Path(os.environ["DATASET"]).resolve()
    run_dir = Path(os.environ["CUDA33_TEST_RUN_DIR"]).resolve()
    swift_cli = os.environ["SWIFT_CLI"]
    assert model.is_dir(), "CUDA-33 local model cache is required"
    assert dataset.is_file(), "CUDA-33 local dataset is required"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_dir = run_dir / "trainer"
    metrics_path = run_dir / "metrics.json"
    train_log = run_dir / "train.log"
    infer_log = run_dir / "reload.log"

    env = os.environ.copy()
    env.update(OUTPUT_DIR=str(output_dir), CUDA33_METRICS=str(metrics_path))
    train_command = ["bash", str(example / "train.sh")]
    train_exit = _run_logged(train_command, cwd=run_dir, env=env, log_path=train_log)
    assert train_exit == 0, f"public Swift SFT failed; inspect {train_log}"
    assert metrics_path.is_file(), "training callback did not write its acceptance metrics"

    metrics = json.loads(metrics_path.read_text())
    assert metrics["requested_steps"] == metrics["completed_steps"] == 3
    assert metrics["expanded_layer_count"] == 26
    assert metrics["added_block_indices"] == [12, 25]
    assert metrics["old_block_trainable_parameters"] == 0
    assert metrics["old_block_parameter_hashes"] > 0
    assert metrics["old_block_changed_parameters"] == 0
    assert metrics["new_block_trainable_parameters"] > 0
    assert metrics["fallback_count"] == 0
    assert [step["step"] for step in metrics["gradient_steps"]] == [1, 2, 3]
    for step in metrics["gradient_steps"]:
        for block in ("12", "25"):
            assert step["blocks"][block]["nonzero_grad_parameters"] > 0
    for block in ("12", "25"):
        assert metrics["updates"][block]["changed_parameters"] > 0

    adapter = output_dir / "checkpoint-3/default"
    adapter_config = adapter / "adapter_config.json"
    adapter_weights = adapter / "adapter_model.safetensors"
    assert adapter_config.is_file() and adapter_weights.is_file()

    predictions = run_dir / "reloaded-predictions.jsonl"
    infer_command = [
        swift_cli, "infer", "--model", str(model), "--model_type", "qwen2", "--template", "qwen",
        "--adapters", str(adapter), "--val_dataset", str(dataset), "--infer_backend", "transformers",
        "--stream", "false", "--max_new_tokens", "8", "--result_path", str(predictions),
    ]
    infer_exit = _run_logged(infer_command, cwd=run_dir, env=env, log_path=infer_log)
    assert infer_exit == 0, f"fresh-process adapter reload failed; inspect {infer_log}"
    assert predictions.is_file() and predictions.stat().st_size > 0
    prediction_rows = sum(bool(line.strip()) for line in predictions.open(encoding="utf-8"))
    assert prediction_rows == 4

    receipt = {
        "test_kind": "new_downstream_regression_not_unchanged_upstream_case",
        "nodeid": "tests/test_llamapro_cuda.py::test_qwen2_llamapro_two_block_sft_and_reload",
        "test_file_sha256": _sha256(Path(__file__).resolve()),
        "repository_commit": os.environ["CUDA33_REPO_COMMIT"],
        "installed_core_commit": os.environ["CUDA33_CORE_COMMIT"],
        "installed_compat_commit": os.environ["CUDA33_COMPAT_COMMIT"],
        "swift_source_commit": os.environ["CUDA33_SWIFT_COMMIT"],
        "device": "cuda",
        "commands": {"train": train_command, "reload": infer_command},
        "exit_codes": {"train": train_exit, "reload": infer_exit},
        "assertions": metrics,
        "adapter_sha256": {
            "config": _sha256(adapter_config), "weights": _sha256(adapter_weights)
        },
        "prediction_rows": prediction_rows,
        "prediction_sha256": _sha256(predictions),
        "log_sha256": {"train": _sha256(train_log), "reload": _sha256(infer_log)},
        "model_config_sha256": _sha256(model / "config.json"),
        "model_weights_sha256": _sha256(model / "model.safetensors"),
        "dataset_sha256": _sha256(dataset),
        "fallback_count": metrics["fallback_count"],
        "passed_failed_skipped": {"passed": 1, "failed": 0, "skipped": 0},
    }
    (run_dir / "test-acceptance.json").write_text(json.dumps(receipt, indent=2) + "\n")
