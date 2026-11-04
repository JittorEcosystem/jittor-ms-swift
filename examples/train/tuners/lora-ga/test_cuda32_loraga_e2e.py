"""Artifact-backed end-to-end acceptance for the completed CUDA-32 run.

This test does not retrain. It compares the saved pre-training and post-training
LoRA tensors, then asks Swift to load the converted adapter in a fresh process
and generate from all retained rows.
"""

import hashlib
import importlib.metadata as metadata
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def _required_path(name):
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is unset; requires the retained CUDA-32 artifacts")
    path = Path(value)
    if not path.exists():
        pytest.skip(f"{name} points to unavailable external artifact: {path}")
    return path


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_saved_loraga_factors_and_fresh_process_reload(tmp_path):
    run = _required_path("CUDA32_TRAIN_RUN")
    model = _required_path("CUDA32_MODEL")
    dataset = _required_path("CUDA32_DATASET")
    swift = _required_path("CUDA32_SWIFT")
    receipt_path = Path(os.environ.get("CUDA32_ACCEPTANCE_RECEIPT", tmp_path / "acceptance.json"))

    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        pytest.skip("nvidia-smi is unavailable; CUDA device cannot be verified on this host")
    device = subprocess.run(
        [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
        check=False, capture_output=True, text=True,
    )
    if device.returncode or not device.stdout.strip():
        pytest.skip("no allocated CUDA device; this acceptance needs the retained RTX 4090 run")

    try:
        import numpy as np
        from safetensors.numpy import load_file
    except ImportError as error:
        pytest.skip(f"host lacks task-local artifact libraries: {error}")

    audit_path = run / "loraga-audit.json"
    initial_path = run / "model/initial_model/adapter_model.safetensors"
    trained_path = run / "model/checkpoint-3/adapter_model.safetensors"
    adapter = run / "model/checkpoint-3/converted/default"
    for path in (audit_path, initial_path, trained_path,
                 adapter / "adapter_config.json", adapter / "adapter_model.safetensors"):
        assert path.is_file(), f"required LoRA-GA artifact missing: {path}"

    audit = json.loads(audit_path.read_text())
    assert audit["completed_optimizer_steps"] == 3
    assert audit["initialized_layer_count"] > 0
    assert audit["changed_factor_count"] > 0
    assert len(audit["step_gradients"]) == 3
    assert all(
        step["nonzero_gradient_parameter_count"] == step["trainable_parameter_count"]
        and not step["missing_gradient_parameters"]
        for step in audit["step_gradients"]
    )

    initial = load_file(str(initial_path))
    trained = load_file(str(trained_path))
    assert initial.keys() == trained.keys()
    changed = [key for key in initial if not np.array_equal(initial[key], trained[key])]
    assert len(changed) == audit["changed_factor_count"] == 336

    assert metadata.version("jittor") == "2.0.2"
    assert metadata.version("ms-swift") == "4.5.2"
    assert metadata.version("lora_ga") == "0.1"
    assert metadata.version("cupy-cuda12x") == "13.6.0"
    assert metadata.version("numpy") == "1.26.4"

    infer_tmp = tmp_path / "fresh-infer-tmp"
    infer_tmp.mkdir()
    child_env = os.environ.copy()
    child_env["TMPDIR"] = str(infer_tmp)
    command = [
        sys.executable, str(Path(__file__).with_name("cuda32_runtime_wrapper.py")),
        str(swift), "infer",
        "--model", str(model), "--model_type", "qwen2", "--template", "qwen",
        "--adapters", str(adapter), "--infer_backend", "transformers",
        "--val_dataset", str(dataset), "--stream", "false", "--max_new_tokens", "4",
        "--torch_dtype", "float32", "--device_map", "cuda:0",
    ]
    log_path = tmp_path / "fresh-process-reload.log"
    with log_path.open("w") as log:
        completed = subprocess.run(
            command, env=child_env, cwd=tmp_path, stdout=log,
            stderr=subprocess.STDOUT, text=True, timeout=1800, check=False,
        )
    assert completed.returncode == 0, log_path.read_text(errors="replace")[-12000:]

    reload_log = log_path.read_text(errors="replace")
    runtime_match = re.search(r"CUDA32_RUNTIME_AUDIT=(\{[^\n]+\})", reload_log)
    assert runtime_match, "fresh inference process did not emit its runtime audit"
    runtime_audit = json.loads(runtime_match.group(1))
    assert runtime_audit["pid"] != os.getpid()
    assert runtime_audit["ppid"] == os.getpid()
    assert runtime_audit["fallback_delta"] == 0
    assert runtime_audit["inference_exit_code"] == 0
    assert runtime_audit["model_placement"]["parameter_count"] > 0
    assert runtime_audit["model_placement"]["cuda_parameter_count"] > 0
    assert all(
        value["record_hashed_files_checked"] > 0
        and not value["record_mismatches"]
        and not value["record_missing_files"]
        for value in runtime_audit["distributions"].values()
    )
    result_match = re.search(r"results have been saved to result_path: `([^`]+)`", reload_log)
    assert result_match, "Swift did not report the fresh inference result path"
    inference_result = Path(result_match.group(1))
    assert inference_result.is_file(), f"reported inference result is missing: {inference_result}"
    rows = [json.loads(line) for line in inference_result.read_text().splitlines() if line.strip()]
    assert len(rows) == 4
    assert all(isinstance(row.get("response"), str) and row["response"] for row in rows)
    summary = re.search(r"num_generated_tokens'[:=]\s*(\d+)", reload_log)
    assert summary and int(summary.group(1)) > 0, "Swift inference summary did not report generated tokens"

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    saved_results = receipt_path.parent / "fresh-inference-results.jsonl"
    saved_log = receipt_path.parent / "fresh-process-reload.log"
    shutil.copy2(inference_result, saved_results)
    shutil.copy2(log_path, saved_log)
    receipt = {
        "status": "passed",
        "training_run": str(run),
        "initialized_layer_count": audit["initialized_layer_count"],
        "optimizer_steps": audit["completed_optimizer_steps"],
        "changed_factor_count": len(changed),
        "fresh_reload_rows": len(rows),
        "generated_tokens": int(summary.group(1)),
        "inference_process": runtime_audit,
        "inference_result_path": str(saved_results),
        "device": device.stdout.strip().splitlines()[0],
        "versions": {name: metadata.version(name) for name in
                     ("jittor", "ms-swift", "lora_ga", "numpy", "cupy-cuda12x")},
        "audit_sha256": _sha256(audit_path),
        "adapter_sha256": _sha256(adapter / "adapter_model.safetensors"),
        "inference_jsonl_sha256": _sha256(saved_results),
        "reload_log_sha256": _sha256(saved_log),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    assert receipt["status"] == "passed"
