"""Opt-in one-GPU acceptance for public Swift SFT with CUDA NEFTune."""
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
    os.environ.get("CUDA16_RUN_NEFTUNE_CUDA") != "1",
    reason="requires the explicitly configured one-GPU CUDA-16 NEFTune fixture",
)
def test_public_swift_sft_neftune_updates_three_cuda_steps(request, tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = root / "examples/train/tuners/neftune/neftune_acceptance.py"
    model = Path(os.environ["CUDA16_MODEL"]).resolve()
    dataset = Path(os.environ["CUDA16_DATASET"]).resolve()
    state = Path(os.environ.get("CUDA16_OUTPUT", str(tmp_path / "neftune"))).resolve()
    expected_source = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    expected_core = json.loads((root / "support/training-protocol.json").read_text())["framework_source_commit"]
    assert model.is_dir() and dataset.is_file()
    assert not state.exists(), f"refusing to overwrite existing acceptance output: {state}"

    command = [sys.executable, str(script), "worker", "--backend", "jittor",
               "--mode", "capture", "--model", str(model), "--dataset", str(dataset),
               "--state", str(state), "--noise", ""]
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MODELSCOPE_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               CUDA16_SOURCE_COMMIT=expected_source)
    completed = subprocess.run(command, cwd=root, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               timeout=int(env.get("CUDA16_TEST_TIMEOUT_SECONDS", "2400")), check=False)
    state.parent.mkdir(parents=True, exist_ok=True)
    log = state.with_suffix(".pytest-child.log")
    log.write_text(completed.stdout, encoding="utf-8")
    assert completed.returncode == 0, f"NEFTune child failed; see {log}\n{completed.stdout[-6000:]}"

    report = state / "measurement.json"
    arrays_path = state / "measurement.npz"
    assert report.is_file() and arrays_path.is_file()
    receipt = json.loads(report.read_text())
    assert receipt["backend"] == "jittor" and receipt["mode"] == "capture"
    assert receipt["source_commit"] == expected_source
    assert receipt["dataset_sha256"] == _sha256(dataset)
    assert receipt["train_end_global_step"] == 3
    assert len(receipt["steps"]) == 3
    assert [step["step"] for step in receipt["steps"]] == [1, 2, 3]
    assert receipt["noise_count"] == 3
    assert receipt["fallback_start"] == receipt["fallback_end"] == 0
    losses = {item["step"]: item["values"].get("loss") for item in receipt["logs"]
              if item["step"] in (1, 2, 3) and "loss" in item["values"]}
    assert set(losses) == {1, 2, 3}
    assert all(np.isfinite(value) for value in losses.values())
    for package in ("jittor", "jittor-compat"):
        assert receipt["framework_identity"][package]["commit"] == expected_core

    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    with np.load(arrays_path, allow_pickle=False) as arrays:
        assert all(np.isfinite(arrays[key]).all() for key in arrays.files)
        names = [name for name in receipt["trainable_names"]]
        assert names
        changed_steps = []
        for step in range(1, 4):
            labels = [arrays[f"batch/{step - 1}/labels"]]
            assert labels[0].size and np.any(labels[0] >= 0)
            input_ids = arrays[f"batch/{step - 1}/input_ids"].reshape(-1).tolist()
            decoded_input = tokenizer.decode(input_ids, skip_special_tokens=False)
            decoded_labels = tokenizer.decode(labels[0].reshape(-1)[labels[0].reshape(-1) >= 0].tolist(),
                                               skip_special_tokens=False)
            matched_rows = [row for row in rows
                            if row["messages"][0]["content"] in decoded_input]
            assert matched_rows, f"batch {step - 1} does not contain a question from the fixture"
            assert any(row["messages"][-1]["content"] in decoded_labels for row in matched_rows), \
                f"the SFT labels do not contain an answer paired with batch {step - 1}'s question"
            assert receipt["steps"][step - 1]["nonzero_gradient_tensor_count"] > 0
            changed = [name for index, name in enumerate(names)
                       if not np.array_equal(arrays[f"initial/{index}"], arrays[f"param/{step}/{index}"])]
            changed_steps.append(len(changed))
        assert all(count > 0 for count in changed_steps), "NEFTune LoRA parameters did not update"

    receipt["pytest_integration"] = {
        "nodeid": request.node.nodeid,
        "command": command,
        "child_log": str(log),
        "child_log_sha256": _sha256(log),
        "pytest_source_sha256": _sha256(Path(__file__).resolve()),
    }
    report.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
