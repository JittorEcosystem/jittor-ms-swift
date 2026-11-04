#!/usr/bin/env python3
"""Identity-fenced runner and receipt writer for the task-local pytest."""

import hashlib
import base64
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET


EXPECTED_CORE = "0a23c2410cf3571e15200466b4caf4019f90d8cf"
EXPECTED_SWIFT = "ff5128777dd3dc5538f1a95fbcc29442c327d7d2"
EXPECTED_SWIFT_HASHES = {
    "pipelines/export/cached_dataset.py": "53bc638483ccbabdceede2b712c65733171c5c28854009045cb675c58709c44e",
    "pipelines/train/sft.py": "024ff2ff4e6755a07c30bcc3dd081106816b31fbb30169d9e27125f0b67be7d0",
    "pipelines/utils.py": "3094be26e265bdd672c3e5f4c44a69c5cd6e42d5fa7ccc2a42a39a29aa77fdc5",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def distribution_vcs_commit(name):
    direct_url = json.loads(metadata.distribution(name).read_text("direct_url.json"))
    return direct_url.get("vcs_info", {}).get("commit_id"), direct_url


def verify_record(distribution):
    checked, without_hash, mismatches = 0, 0, []
    for entry in distribution.files or ():
        if entry.hash is None:
            without_hash += 1
            continue
        target = Path(distribution.locate_file(entry))
        try:
            actual = base64.urlsafe_b64encode(
                hashlib.new(entry.hash.mode, target.read_bytes()).digest()
            ).decode().rstrip("=")
        except OSError as error:
            mismatches.append({"path": str(entry), "error": str(error)})
            continue
        checked += 1
        if actual != entry.hash.value:
            mismatches.append({"path": str(entry), "expected": entry.hash.value, "actual": actual})
    return {"hashed_entries_verified": checked, "entries_without_hash": without_hash,
            "mismatch_count": len(mismatches), "mismatches": mismatches}


def main():
    test_file = Path(os.environ["CUDA19_TEST_FILE"]).resolve()
    log_file = Path(os.environ["CUDA19_TEST_LOG"]).resolve()
    report_file = Path(os.environ["CUDA19_TEST_RECEIPT"]).resolve()
    junit_file = report_file.with_name("pytest-results.xml")
    output_dir = Path(os.environ["CUDA19_TEST_OUTPUT_DIR"]).resolve()
    receipt = {
        "schema_version": 1,
        "classification": "task-local cached-consumption pytest; adapted local cached export/model; not an unchanged upstream training test",
        "new_repository_commit": "f5c8e713d59e63499fdac6d5bab0bb50813a7f00",
        "new_repository_path": "/home/xinshen/projects/jittor-ms-swift-cuda-20261102/formal-downstream",
        "swift_source_commit_expected": EXPECTED_SWIFT,
        "core_source_commit_expected": EXPECTED_CORE,
        "pytest_file": str(test_file),
        "pytest_file_sha256": sha256(test_file),
        "audit_plugin": os.environ["CUDA19_AUDIT_PLUGIN"],
        "audit_plugin_sha256": sha256(os.environ["CUDA19_AUDIT_PLUGIN"]),
        "command": os.environ["CUDA19_EXACT_TEST_COMMAND"],
        "nodeid": None,
        "pytest_exit_code": None,
        "exit_code": 1,
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "device": None,
        "node": os.environ.get("SLURMD_NODENAME"),
        "gpu": None,
        "runtime": {},
        "installed_swift_source_sha256": {},
        "fallback_before": None,
        "fallback_after": None,
        "input_adaptation": {
            "model": os.environ["CUDA19_MODEL_DIR"],
            "cached_dataset": os.environ["CUDA19_CACHE_TRAIN"],
            "cached_dataset_source_job": "154871",
            "cached_dataset_source_sha256": "5838d51107a8a65ee7aec54ce62fd6de0097024b8d9411fcdb2941affad649de",
            "cached_rows": int(os.environ["CUDA19_EXPECTED_SAMPLE_COUNT"]),
            "max_steps": int(os.environ["CUDA19_MAX_STEPS"]),
            "network_downloads": "disabled",
            "algorithm": "public swift.sft_main with --cached_dataset; upstream get_cached_dataset and Trainer path unchanged",
        },
        "postconditions": {
            "cached_branch_called": False,
            "nonzero_updates": False,
            "finite_loss": False,
            "saved_adapter_checkpoint": False,
        },
        "pytest_log": str(log_file),
        "pytest_log_sha256": None,
        "artifacts": {},
    }

    status = 1
    try:
        import torch
        import jittor as jt

        core_commit, core_url = distribution_vcs_commit("jittor")
        compat_commit, compat_url = distribution_vcs_commit("jittor-compat")
        if core_commit != EXPECTED_CORE or compat_commit != EXPECTED_CORE:
            raise RuntimeError(f"installed VCS identity mismatch: jittor={core_commit}; compat={compat_commit}")
        if os.environ.get("CUDA19_ACTUAL_CORE_COMMIT") != core_commit:
            raise RuntimeError("declared actual core identity does not match installed VCS metadata")
        core_record = verify_record(metadata.distribution("jittor"))
        compat_record = verify_record(metadata.distribution("jittor-compat"))
        if core_record["mismatch_count"] or compat_record["mismatch_count"]:
            raise RuntimeError("core/compat RECORD verification failed")

        swift_distribution = metadata.distribution("ms-swift")
        if swift_distribution.version != "4.5.2":
            raise RuntimeError(f"unexpected ms-swift version: {swift_distribution.version}")
        swift_root = Path(importlib.util.find_spec("swift").origin).resolve().parent
        for relative, expected_hash in EXPECTED_SWIFT_HASHES.items():
            actual_hash = sha256(swift_root / relative)
            receipt["installed_swift_source_sha256"][relative] = actual_hash
            if actual_hash != expected_hash:
                raise RuntimeError(f"installed Swift source hash mismatch for {relative}: {actual_hash}")

        tensor_probe = torch.ones(2, device="cuda").sum()
        jt.sync_all()
        if not isinstance(tensor_probe, jt.Var) or str(tensor_probe.device).split(":")[0] != "cuda":
            raise RuntimeError("CUDA Jittor compatibility probe failed")
        fallback_initial = int(jt.core.backend_fallback_count())
        receipt["fallback_before"] = fallback_initial
        if fallback_initial != 0:
            raise RuntimeError(f"nonzero initial backend fallback count: {fallback_initial}")
        receipt["device"] = str(tensor_probe.device)
        receipt["gpu"] = torch.cuda.get_device_name()
        receipt["runtime"] = {
            "python": sys.version,
            "jittor_version": metadata.version("jittor"),
            "compat_version": metadata.version("jittor-compat"),
            "ms_swift_version": swift_distribution.version,
            "jittor_vcs_commit": core_commit,
            "jittor_compat_vcs_commit": compat_commit,
            "jittor_direct_url": core_url,
            "compat_direct_url": compat_url,
            "torch_version": torch.__version__,
            "torch_probe_device": str(tensor_probe.device),
            "core_record_verification": core_record,
            "compat_record_verification": compat_record,
        }

        downstream = metadata.distribution("jittor-ms-swift")
        direct_url_text = downstream.read_text("direct_url.json")
        direct_url = json.loads(direct_url_text) if direct_url_text else {}
        record_check = verify_record(downstream)
        if record_check["mismatch_count"]:
            raise RuntimeError(f"downstream package RECORD verification failed: {record_check['mismatches'][:3]}")
        task_source = os.environ["CUDA19_DOWNSTREAM_SOURCE"]
        receipt["installed_downstream"] = {
            "version": downstream.version,
            "direct_url": direct_url,
            "source_path": task_source,
            "metadata_path": str(getattr(downstream, "_path", "")),
            "head": subprocess.check_output(
                ["git", "-C", task_source, "rev-parse", "HEAD"], text=True
            ).strip(),
        }
        expected_downstream_commit = os.environ["CUDA19_DOWNSTREAM_COMMIT"]
        vcs_commit = direct_url.get("vcs_info", {}).get("commit_id")
        if receipt["installed_downstream"]["head"] != expected_downstream_commit or vcs_commit != expected_downstream_commit:
            raise RuntimeError(
                f"downstream VCS identity mismatch: head={receipt['installed_downstream']['head']} "
                f"direct_url={vcs_commit} expected={expected_downstream_commit}"
            )
        recipe_files = {}
        for relative in ("compatibility.json", "support/training-protocol.json"):
            path = Path(task_source) / relative
            recipe_files[relative] = {"path": str(path), "sha256": sha256(path)}
            recipe = json.loads(path.read_text())
            declared = recipe.get("framework_source_commit")
            if declared != EXPECTED_CORE:
                raise RuntimeError(f"{relative} declares {declared!r}, expected installed core {EXPECTED_CORE}")
        receipt["recipe_file_sha256"] = recipe_files
        receipt["installed_downstream"]["vcs_commit"] = vcs_commit
        receipt["installed_downstream"]["record_verification"] = record_check

        runner_env = os.environ.copy()
        runner_env["PYTHONPATH"] = os.pathsep.join(
            value for value in (str(test_file.parent), runner_env.get("PYTHONPATH", "")) if value
        )
        command = [
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "--junitxml", str(junit_file),
            f"{test_file}::test_sft_consumes_exported_cached_dataset_and_saves_adapter",
        ]
        receipt["executed_argv"] = command
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("w") as log:
            completed = subprocess.run(command, env=runner_env, stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt["pytest_exit_code"] = completed.returncode

        if junit_file.is_file():
            root = ET.parse(junit_file).getroot()
            cases = root.findall(".//testcase")
            receipt["reports"] = [{
                "classname": case.attrib.get("classname"),
                "name": case.attrib.get("name"),
                "nodeid": (case.attrib.get("classname", "") + "::" + case.attrib.get("name", "")),
                "failure": bool(case.find("failure") is not None),
                "skipped": bool(case.find("skipped") is not None),
            } for case in cases]
            receipt["passed"] = sum(not row["failure"] and not row["skipped"] for row in receipt["reports"])
            receipt["failed"] = sum(row["failure"] for row in receipt["reports"])
            receipt["skipped"] = sum(row["skipped"] for row in receipt["reports"])
            if len(receipt["reports"]) == 1:
                receipt["nodeid"] = receipt["reports"][0]["nodeid"]

        jt.sync_all()
        receipt["fallback_after"] = int(jt.core.backend_fallback_count())
        if receipt["fallback_after"] != fallback_initial:
            raise RuntimeError("backend fallback counter changed during pytest")

        dataset_receipt = Path(os.environ["CUDA19_DATASET_RECEIPT"])
        train_receipt = Path(os.environ["CUDA19_TRAIN_RECEIPT"])
        if dataset_receipt.is_file():
            receipt["cache_consumption_receipt"] = json.loads(dataset_receipt.read_text())
            receipt["postconditions"]["cached_branch_called"] = receipt["cache_consumption_receipt"].get("cache_branch_called") is True
        if train_receipt.is_file():
            receipt["training_receipt"] = json.loads(train_receipt.read_text())
            training = receipt["training_receipt"]
            receipt["postconditions"]["nonzero_updates"] = bool(training.get("changed_trainable_tensors"))
            receipt["postconditions"]["finite_loss"] = bool(training.get("losses")) and all(
                row.get("loss") is not None and float(row["loss"]) == float(row["loss"])
                for row in training["losses"]
            )

        checkpoints = [path for path in output_dir.glob("**/checkpoint-2") if path.is_dir()]
        saved = [path for checkpoint in checkpoints for pattern in ("adapter_model.safetensors", "adapter_model.bin")
                 for path in checkpoint.rglob(pattern) if path.is_file() and path.stat().st_size]
        receipt["postconditions"]["saved_adapter_checkpoint"] = bool(saved)
        receipt["artifacts"]["adapter_weights"] = [str(path) for path in saved]

        expected_module = "test_cached_dataset_sft"
        expected_test = "test_sft_consumes_exported_cached_dataset_and_saves_adapter"
        report = receipt["reports"][0] if len(receipt["reports"]) == 1 else {}
        class_tail = (report.get("classname") or "").rsplit(".", 1)[-1]
        node_matches = class_tail == expected_module and report.get("name") == expected_test
        receipt["nodeid_matches_expected"] = node_matches
        required = all(receipt["postconditions"].values())
        if completed.returncode == 0 and receipt["passed"] == 1 and receipt["failed"] == 0 and receipt["skipped"] == 0 and node_matches and required:
            status = 0
        else:
            raise RuntimeError("pytest result or one or more cached-consumption postconditions failed")
    except BaseException as error:
        receipt["error"] = repr(error)
        receipt["error_type"] = type(error).__name__
        receipt["traceback"] = traceback.format_exc()
    finally:
        receipt["exit_code"] = status
        receipt["pytest_log_sha256"] = sha256(log_file) if log_file.is_file() else None
        atomic_json(report_file, receipt)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
