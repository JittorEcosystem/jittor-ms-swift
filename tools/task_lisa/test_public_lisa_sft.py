"""Bounded CUDA regression derived from Swift's official full-SFT minimal case.

The pinned Swift snapshot has no LISA-specific test node. This regression keeps
the public ``swift sft`` entry, Qwen2-0.5B, and full-parameter training from
``tests/train/test_sft.py::test_full_sft_minimal``; it uses the task's already
cached local JSONL instead of the uncached upstream Alpaca dataset, enables the
official LISA callback, and adds assertions for its schedule, gradients,
updates, cross-runtime trace, and zero fallback. It is not an unchanged
upstream test.
"""
import base64
import csv
import hashlib
import json
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys


def test_public_lisa_sft_seed42_three_steps_against_native():
    source = Path(os.environ["CUDA14_LISA_TEST_SOURCE"]).resolve()
    output = Path(os.environ["CUDA14_LISA_TEST_OUTPUT"]).resolve()
    reference = Path(os.environ["CUDA14_LISA_TEST_REFERENCE"]).resolve()
    model = Path(os.environ["CUDA14_LISA_TEST_MODEL"]).resolve()
    dataset = Path(os.environ["CUDA14_LISA_TEST_DATASET"]).resolve()
    downstream = Path(os.environ["CUDA14_LISA_DOWNSTREAM_SOURCE"]).resolve()
    downstream_target = Path(os.environ["CUDA14_LISA_DOWNSTREAM_TARGET"]).resolve()
    expected_downstream_commit = os.environ["CUDA14_LISA_DOWNSTREAM_COMMIT"]
    probe = source / "public_sft_probe.py"
    comparator = source / "compare_public_sft.py"
    candidate = output / "candidate-seed42"
    comparison = output / "comparison-seed42.json"
    logs = output / "logs"

    assert probe.is_file() and comparator.is_file()
    assert model.is_dir() and dataset.is_file() and reference.is_dir()
    assert not output.exists(), "test output must be new"
    assert all((reference / ("step-%d.npz" % step)).is_file() for step in range(1, 4))
    assert downstream.is_dir() and downstream_target.is_dir()
    logs.mkdir(parents=True)

    actual_downstream_commit = subprocess.check_output(
        ["git", "-C", str(downstream), "rev-parse", "HEAD"], text=True).strip()
    downstream_status = subprocess.check_output(
        ["git", "-C", str(downstream), "status", "--porcelain"], text=True).strip()
    assert actual_downstream_commit == expected_downstream_commit
    assert downstream_status == "", "frozen downstream VCS source must be clean"

    downstream_dist = importlib.metadata.distribution("jittor-ms-swift")
    direct_url = json.loads(downstream_dist.read_text("direct_url.json"))
    vcs = direct_url.get("vcs_info", {})
    assert vcs.get("vcs") == "git"
    assert vcs.get("commit_id") == expected_downstream_commit
    assert Path(direct_url["url"].removeprefix("file://")).resolve() == downstream

    record = downstream_dist.read_text("RECORD")
    assert record is not None
    record_checked = 0
    for row in csv.reader(record.splitlines()):
        relative_path, recorded_hash = row[0], row[1]
        installed_file = downstream_dist.locate_file(relative_path)
        assert installed_file.is_file(), f"installed RECORD file is missing: {relative_path}"
        if recorded_hash:
            algorithm, expected_digest = recorded_hash.split("=", 1)
            actual_digest = base64.urlsafe_b64encode(
                hashlib.new(algorithm, installed_file.read_bytes()).digest()
            ).decode("ascii").rstrip("=")
            assert actual_digest == expected_digest, f"installed RECORD hash mismatch: {relative_path}"
            record_checked += 1
    assert record_checked > 0

    source_manifest = {}
    for relative_path in subprocess.check_output(
            ["git", "-C", str(downstream), "ls-files", "-z"], text=False).split(b"\0"):
        if not relative_path:
            continue
        name = relative_path.decode("utf-8")
        if name.startswith("jittor_ms_swift/"):
            source_file = downstream / name
            installed_file = downstream_target / name
            assert installed_file.is_file(), f"source manifest file is not installed: {name}"
            source_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
            installed_hash = hashlib.sha256(installed_file.read_bytes()).hexdigest()
            assert installed_hash == source_hash, f"installed package differs from VCS source: {name}"
            source_manifest[name] = source_hash
    assert source_manifest

    recipe_paths = ("compatibility.json", "support/training-protocol.json")
    compatibility = json.loads((downstream / "compatibility.json").read_text())
    training_protocol = json.loads((downstream / "support/training-protocol.json").read_text())
    expected_framework_commit = "fa124604ffbca11ec2236b647d0725621d5b1298"
    expected_swift_commit = "ff5128777dd3dc5538f1a95fbcc29442c327d7d2"
    assert compatibility["framework_source_commit"] == expected_framework_commit
    assert training_protocol["framework_source_commit"] == expected_framework_commit
    assert compatibility["upstream_commit"] == expected_swift_commit
    assert training_protocol["upstream_commit"] == expected_swift_commit
    recipe_hashes = {
        name: hashlib.sha256((downstream / name).read_bytes()).hexdigest()
        for name in recipe_paths
    }
    recipe_sha256 = hashlib.sha256(
        json.dumps(recipe_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    (output / "source-identity.json").write_text(json.dumps({
        "downstream_commit": actual_downstream_commit,
        "downstream_worktree_clean": not downstream_status,
        "direct_url": direct_url,
        "distribution_version": downstream_dist.version,
        "record_hashes_verified": record_checked,
        "source_manifest_scope": "all tracked jittor_ms_swift package files",
        "source_manifest": source_manifest,
        "recipe_hashes": recipe_hashes,
        "recipe_sha256": recipe_sha256,
    }, sort_keys=True, indent=2) + "\n")

    probe_command = [
        sys.executable, str(probe), "--runtime", "jittor", "--model", str(model),
        "--dataset", str(dataset), "--seed", "42", "--steps", "3", "--output", str(candidate),
    ]
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MODELSCOPE_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", WANDB_DISABLED="true", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1")
    with (logs / "probe.stdout.log").open("x") as stdout, (logs / "probe.stderr.log").open("x") as stderr:
        probe_result = subprocess.run(probe_command, env=env, stdout=stdout, stderr=stderr, text=True)
    assert probe_result.returncode == 0, "public LISA SFT failed; see probe logs"

    run = json.loads((candidate / "run.json").read_text())
    assert (run["runtime"], run["seed"], run["steps"], run["dtype"], run["full_tuner"],
            run["lisa_activated_layers"], run["lisa_step_interval"]) == (
                "jittor", 42, 3, "float32", True, 2, 1)
    assert run["active_layers"] == {"1": [2, 3], "2": [4, 5], "3": [6, 7]}
    assert all(value is True for step in run["inactive_layer_unchanged"].values()
               for value in step.values())
    assert all(int(count) > 0 for step in run["layer_update_counts"].values()
               for count in step.values())
    assert run["fallback_before"] == run["fallback_after"] == 0
    assert run["swift_version"] == "4.5.2"
    assert run["device_name"].startswith("NVIDIA GeForce RTX 4090")
    assert {name: value["commit"] for name, value in run["framework_receipts"].items()} == {
        "jittor": "fa124604ffbca11ec2236b647d0725621d5b1298",
        "jittor-compat": "fa124604ffbca11ec2236b647d0725621d5b1298",
    }
    swift_url = json.loads(importlib.metadata.distribution("ms-swift").read_text(
        "direct_url.json"))["url"]
    assert swift_url.endswith("ff5128777dd3dc5538f1a95fbcc29442c327d7d2")

    compare_command = [
        sys.executable, str(comparator), "--oracle", str(reference), "--candidate", str(candidate),
        "--output", str(comparison),
    ]
    with (logs / "compare.stdout.log").open("x") as stdout, (logs / "compare.stderr.log").open("x") as stderr:
        compare_result = subprocess.run(compare_command, env=env, stdout=stdout, stderr=stderr, text=True)
    assert compare_result.returncode == 0, "approved trajectory gate failed; see comparison and logs"
    summary = json.loads(comparison.read_text())
    assert summary["passed"] is True and summary["failed_fields"] == 0
    assert summary["fields_compared"] == 2361
