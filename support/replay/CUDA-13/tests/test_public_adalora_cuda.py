"""Opt-in one-GPU acceptance for the public Swift AdaLoRA training path.

The existing CUDA-13 probe owns the numerical and Trainer instrumentation.
This pytest gives that accepted protocol a discoverable, task-specific nodeid
and checks its output as a subprocess so a native crash cannot take down pytest.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@pytest.mark.skipif(
    os.environ.get("CUDA13_RUN_ADALORA_CUDA") != "1",
    reason="requires the explicitly configured one-GPU CUDA-13 AdaLoRA fixture",
)
def test_public_swift_adalora_trains_three_cuda_steps(request, tmp_path):
    root = Path(__file__).resolve().parents[1]
    model = Path(os.environ["CUDA13_MODEL"]).resolve()
    dataset = Path(os.environ["CUDA13_DATASET"]).resolve()
    initial_state = Path(os.environ["CUDA13_NATIVE_INITIAL_STATE"]).resolve()
    upstream = Path(os.environ["CUDA13_SWIFT_SOURCE"]).resolve()
    wheel = Path(os.environ["CUDA13_SWIFT_WHEEL"]).resolve()
    expected_core = json.loads((root / "support/training-protocol.json").read_text())["framework_source_commit"]
    output = Path(os.environ.get("CUDA13_OUTPUT", str(tmp_path / "adalora"))).resolve()
    assert all(path.exists() for path in (model, dataset, initial_state, upstream, wheel))
    assert not output.exists(), f"refusing to overwrite existing acceptance output: {output}"

    command = [
        sys.executable, str(root / "tools/training/adalora_training_probe.py"),
        "--root", str(root), "--model", str(model), "--dataset", str(dataset),
        "--initial-state", str(initial_state), "--upstream", str(upstream),
        "--wheel", str(wheel), "--output", str(output), "--runtime", "jittor",
        "--device", "cuda", "--seed", "0",
    ]
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MODELSCOPE_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               CUDA_VISIBLE_DEVICES=env.get("CUDA_VISIBLE_DEVICES", "0"))
    completed = subprocess.run(command, cwd=root, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               timeout=int(env.get("CUDA13_TEST_TIMEOUT_SECONDS", "2400")), check=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_suffix(".pytest-child.log")
    log.write_text(completed.stdout, encoding="utf-8")
    assert completed.returncode == 0, f"AdaLoRA child failed; see {log}\n{completed.stdout[-6000:]}"

    report = output.with_suffix(".json")
    arrays_path = output.with_suffix(".npz")
    assert report.is_file() and arrays_path.is_file()
    receipt = json.loads(report.read_text())
    assert receipt["status"] == "passed"
    assert receipt["runtime"] == "jittor" and receipt["device"] == "cuda"
    assert receipt["dataset_sha256"] == _sha256(dataset)
    assert receipt["steps"] == {"forwards": 3, "gradient_steps": 3, "updates": 3}
    assert receipt["fallback_before"] == receipt["fallback_after"]
    assert receipt["fallback_after"] == 0
    for package in ("jittor", "jittor-compat"):
        assert receipt["framework_identity"][package]["commit"] == expected_core
    assert receipt["swift_distribution"]["version"] == "4.5.2"

    with np.load(arrays_path, allow_pickle=False) as arrays:
        keys = set(arrays.files)
        names = receipt["identity"]["trainable_parameters"]
        previous = {name: arrays[f"initial/parameter/{name}"].copy() for name in names}
        assert previous
        rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        for step in range(3):
            input_key = f"step/{step}/input/input_ids"
            label_key = f"step/{step}/input/labels"
            assert input_key in keys and label_key in keys
            input_ids = arrays[input_key].reshape(-1).tolist()
            labels = arrays[label_key].reshape(-1)
            assert labels.size and np.any(labels >= 0)
            messages = rows[step]["messages"]
            question, answer = messages[0]["content"], messages[-1]["content"]
            assert question in tokenizer.decode(input_ids, skip_special_tokens=False)
            decoded_labels = tokenizer.decode(labels[labels >= 0].tolist(), skip_special_tokens=False)
            assert answer in decoded_labels, f"the SFT labels do not contain row {step}'s response"
            loss = arrays[f"step/{step}/output/loss"]
            assert np.isfinite(loss).all()
            changed = 0
            for name in names:
                after = arrays[f"step/{step}/parameter/post_update/{name}"]
                changed += not np.array_equal(previous[name], after)
                previous[name] = after.copy()
            assert changed > 0, f"AdaLoRA parameter did not update at step {step + 1}"

    receipt["pytest_integration"] = {
        "nodeid": request.node.nodeid,
        "command": command,
        "child_log": str(log),
        "child_log_sha256": _sha256(log),
        "pytest_source_sha256": _sha256(Path(__file__).resolve()),
    }
    report.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
