"""New CUDA-29 regression tests for public PiSSA and OLoRA initialization.

The pinned upstream snapshot has generic LoRA injection/reload tests, but no
test that selects PiSSA or OLoRA through `swift sft`. These tests exercise each
public CLI path, assert the numerical/optimizer audit receipts, then reload the
saved adapter in a separate process.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
ALGORITHMS = ("pissa", "olora")


def _run_and_log(command, env, log_path):
    result = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_path.write_text(result.stdout)
    return result.returncode


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_public_init_three_updates_and_fresh_process_reload(algorithm, request):
    """Run public SFT init, prove factor/output/gradient/update invariants, and reload."""
    required = (
        "C29_TEST_RUN_ROOT", "C29_TASK_ROOT", "C29_MODEL", "C29_DATA", "C29_PYTHON",
        "C29_CACHE", "C29_CORE_SOURCE_PATH", "C29_SWIFT_SOURCE", "C29_CUPY_WHEEL_ROOT",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        pytest.skip(
            "CUDA-29 integration test requires its Slurm task assets and runtime; "
            f"missing environment variables: {missing}"
        )

    task_root = Path(os.environ["C29_TEST_RUN_ROOT"]).resolve()
    run_root = task_root / algorithm
    run_root.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(C29_ROOT=str(run_root), C29_TASK_ROOT=str(Path(os.environ["C29_TASK_ROOT"]).resolve()))

    train_script = REPO_ROOT / "examples" / "train" / "tuners" / algorithm / "train.sh"
    train_command = ["bash", str(train_script)]
    train_exit = _run_and_log(train_command, env, run_root / "public-sft.log")
    assert train_exit == 0, f"public {algorithm} SFT failed; see {run_root / 'public-sft.log'}"

    runtime = json.loads((run_root / "runtime.json").read_text())
    assert runtime["status"] == "passed"
    assert runtime["core_commit"] == "507742d6c03fcad9a8609d078811dc5c4f7eea00"
    assert runtime["swift_commit"] == "ff5128777dd3dc5538f1a95fbcc29442c327d7d2"
    assert runtime["cupy_cuda_probe"]["status"] == "passed"
    assert runtime["probe_device"] == "device"
    assert runtime["fallback_before"] == runtime["fallback_after"] == 0

    events_path = run_root / "evidence" / "events.json"
    events = json.loads(events_path.read_text())
    initial = next(event for event in events if event["event"] == "public_init_check")
    assert initial["algorithm"] == algorithm
    assert initial["factorization_reconstructed"] is True
    assert initial["initial_output_preserved"] is True
    assert initial["max_abs_weight_reconstruction_error"] <= 1e-3
    assert initial["max_abs_initial_logit_error"] <= 1e-3

    parameters = next(event for event in events if event["event"] == "initial_parameters")
    assert algorithm in parameters["public_init_lora_weights"].lower()
    gradients = [event for event in events if event["event"] == "gradients"]
    updates = [event for event in events if event["event"] == "parameter_updates"]
    assert len(gradients) == len(updates) == 3
    assert all(any(item["nonzero"] > 0 for item in event["parameters"].values()) for event in gradients)
    assert all(event["changed_parameters"] > 0 for event in updates)
    assert any(event["event"] == "train_complete" and event["global_step"] == 3 for event in events)

    adapter = run_root / "output" / "checkpoint-3" / "converted" / "default"
    assert (adapter / "adapter_config.json").is_file()
    reload_command = [
        os.environ["C29_PYTHON"], str(REPO_ROOT / "tools" / "task_pissa_olora" / "reload_adapter.py"),
        "--model", os.environ["C29_MODEL"], "--adapter", str(adapter),
        "--probe-inputs", str(run_root / "evidence" / "probe-inputs.npz"),
        "--expected-logits", str(run_root / "evidence" / "final-logits.npz"),
        "--output", str(run_root / "reload.json"),
    ]
    reload_exit = _run_and_log(reload_command, env, run_root / "fresh-process-reload.log")
    assert reload_exit == 0, f"fresh-process {algorithm} reload failed; see {run_root / 'fresh-process-reload.log'}"
    reload = json.loads((run_root / "reload.json").read_text())
    assert reload["status"] == "passed"
    assert reload["backend_fallback_count"] == 0
    assert reload["max_abs_logit_error"] <= 1e-4

    test_receipt = {
        "status": "passed",
        "new_regression_test": True,
        "nodeid": request.node.nodeid,
        "pytest_command": [sys.executable, "-m", "pytest", "-q", "-ra", *map(str, request.config.args)],
        "downstream_commit": runtime["downstream_commit"],
        "core_commit": runtime["core_commit"],
        "swift_commit": runtime["swift_commit"],
        "test_file_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_command": train_command,
        "train_exit_code": train_exit,
        "reload_command": reload_command,
        "reload_exit_code": reload_exit,
        "gpu": runtime["gpu"],
        "probe_device": runtime["probe_device"],
        "fallback_before": runtime["fallback_before"],
        "fallback_after": runtime["fallback_after"],
        "max_abs_weight_reconstruction_error": initial["max_abs_weight_reconstruction_error"],
        "max_abs_initial_logit_error": initial["max_abs_initial_logit_error"],
        "max_abs_reload_logit_error": reload["max_abs_logit_error"],
        "optimizer_updates": len(updates),
        "runtime_report_sha256": hashlib.sha256((run_root / "runtime.json").read_bytes()).hexdigest(),
        "events_sha256": hashlib.sha256(events_path.read_bytes()).hexdigest(),
        "reload_report_sha256": hashlib.sha256((run_root / "reload.json").read_bytes()).hexdigest(),
        "train_log_sha256": hashlib.sha256((run_root / "public-sft.log").read_bytes()).hexdigest(),
        "reload_log_sha256": hashlib.sha256((run_root / "fresh-process-reload.log").read_bytes()).hexdigest(),
    }
    (run_root / "acceptance-test.json").write_text(json.dumps(test_receipt, indent=2) + "\n")
