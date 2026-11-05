"""One-step CUDA integration test for the public Swift streaming SFT entrypoint.

The child process runs ``swift.cli.sft`` through its installed CLI module and
records the real Trainer batch, target labels, CUDA loss, parameter updates,
installed VCS identities, and backend-fallback counter. Dataset internals are
not monkeypatched.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@pytest.mark.skipif(
    os.environ.get("CUDA22_RUN_STREAMING_CUDA") != "1",
    reason="requires the explicitly configured one-GPU CUDA-22 streaming fixture",
)
def test_public_swift_sft_streaming_updates_one_batch_on_cuda(request):
    repo = Path(__file__).resolve().parents[1]
    probe = Path(__file__).with_name("streaming_public_sft_probe.py").resolve()
    model = Path(os.environ["CUDA22_STREAMING_MODEL"]).resolve()
    dataset = Path(os.environ["CUDA22_STREAMING_JSONL"]).resolve()
    output_root = Path(os.environ["CUDA22_STREAMING_OUTPUT_ROOT"]).resolve()
    expected_core = os.environ["CUDA22_EXPECTED_CORE_COMMIT"]
    expected_downstream = os.environ["CUDA22_EXPECTED_DOWNSTREAM_COMMIT"]

    if not model.is_dir() or not dataset.is_file():
        pytest.fail("the test requires the existing local model and JSONL fixture")
    if output_root.exists() and any(output_root.iterdir()):
        pytest.fail(f"output directory must be fresh: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    child_output = output_root / "cli-output"
    stdout_path = output_root / "swift-cli.stdout.log"
    stderr_path = output_root / "swift-cli.stderr.log"
    process_receipt_path = output_root / "child-process-receipt.json"
    receipt_path = child_output / "streaming-receipt.json"
    env = os.environ.copy()
    env["CUDA22_STREAMING_MAX_STEPS"] = "1"

    command = [sys.executable, str(probe), str(model), str(dataset), str(child_output)]
    completed = subprocess.run(
        command,
        cwd=repo,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=int(os.environ.get("CUDA22_STREAMING_TIMEOUT_SECONDS", "900")),
        check=False,
    )
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")

    process_receipt = {
        "test_nodeid": request.node.nodeid,
        "test_file": str(Path(__file__).resolve()),
        "test_file_sha256": _sha256(Path(__file__).resolve()),
        "child_probe": str(probe),
        "child_probe_sha256": _sha256(probe),
        "command": command,
        "cwd": str(repo),
        "python_executable": sys.executable,
        "child_exit_code": completed.returncode,
        "stdout_path": str(stdout_path),
        "stdout_sha256": _sha256(stdout_path),
        "stderr_path": str(stderr_path),
        "stderr_sha256": _sha256(stderr_path),
        "streaming_receipt_path": str(receipt_path),
        "expected_core_commit": expected_core,
        "expected_downstream_commit": expected_downstream,
    }
    process_receipt_path.write_text(
        json.dumps(process_receipt, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    assert completed.returncode == 0, (
        f"public Swift SFT child exited {completed.returncode}; see {stderr_path}\n"
        f"stdout tail:\n{completed.stdout[-4000:]}\nstderr tail:\n{completed.stderr[-4000:]}"
    )
    assert receipt_path.is_file(), "the public CLI child did not write its training receipt"

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    source = receipt["source"]
    assert source["framework_receipts"]["jittor"]["commit"] == expected_core
    assert source["framework_receipts"]["jittor-compat"]["commit"] == expected_core
    assert source["downstream_install"]["downstream_commit"] == expected_downstream
    assert source["dataset_sha256"] == _sha256(dataset)
    assert receipt["config"]["entrypoint"] == "swift sft"
    assert receipt["config"]["streaming"] is True
    assert receipt["config"]["max_steps"] == 1
    assert "no datasets monkeypatch" in receipt["config"]["dataset_epoch_storage"]
    assert receipt["result"] == "pass"
    assert receipt["fallback_count_after"] == receipt["fallback_count_before"]

    steps = receipt["steps"]
    assert len(steps) == 1
    step = steps[0]
    assert step["step"] == 1
    assert step["source_row_index"] == 0
    assert step["question"] in step["decoded_input"]
    assert step["expected_response"] in step["decoded_labels"]
    assert any(token >= 0 for token in step["labels"])
    assert math.isfinite(step["loss"])
    assert step["changed_parameter_count"] > 0

    receipt["pytest_integration"] = process_receipt
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
