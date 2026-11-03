#!/usr/bin/env python3
"""Verify an existing CUDA-24 Swift run and its installed VCS receipts."""
import argparse
import base64
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from safetensors.numpy import load_file


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def commit_from_receipt(receipt):
    return receipt.get("vcs_info", {}).get("commit_id")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("site", type=Path)
    parser.add_argument("repo_commit")
    parser.add_argument("compat_commit")
    parser.add_argument("core_commit")
    parser.add_argument("repo_checkout", type=Path)
    args = parser.parse_args()

    out = args.output.resolve()
    model = args.model.resolve()
    site = args.site.resolve()
    trainer = out / "trainer"
    states = sorted(trainer.rglob("trainer_state.json"))
    if not states:
        raise SystemExit(f"missing TrainerState.json under {trainer}")
    state = max((json.loads(p.read_text()) for p in states),
                key=lambda item: int(item.get("global_step", 0)))
    step = int(state["global_step"])
    max_steps = int(state.get("max_steps", 12))
    evaluations = [record for record in state.get("log_history", [])
                   if "eval_loss" in record]
    if not (0 < step < max_steps):
        raise SystemExit(f"expected early stop before max_steps={max_steps}, got {step}")
    if len(evaluations) < 2:
        raise SystemExit(f"expected multiple real evaluations, got {len(evaluations)}")

    callback_log = (out / "swift-sft.log").read_text(errors="replace")
    reason = f"Training stop because of eval metric is stable at step {step}"
    if reason not in callback_log:
        raise SystemExit(f"missing Swift callback reason: {reason}")

    checkpoints = sorted(trainer.rglob("adapter_model.safetensors"),
                         key=lambda p: int(p.parent.name.rsplit("-", 1)[-1]))
    if not checkpoints:
        raise SystemExit("missing adapter checkpoint")
    adapter = checkpoints[-1]
    weights = load_file(str(adapter))
    lora_b = [value for name, value in weights.items() if "lora_B" in name]
    if not lora_b:
        raise SystemExit("checkpoint contains no LoRA-B tensors")
    max_abs = max(float(np.abs(value).max()) for value in lora_b)
    if not math.isfinite(max_abs) or max_abs <= 0:
        raise SystemExit(f"LoRA-B shows no parameter update (max_abs={max_abs})")

    install = json.loads((out / "newrepo-install.json").read_text())
    repo_receipt = install["repo_package_direct_url"]
    if commit_from_receipt(repo_receipt) != args.repo_commit:
        raise SystemExit(f"downstream VCS commit mismatch: {repo_receipt}")
    actual_checkout = subprocess.check_output(
        ["git", "-C", str(args.repo_checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_checkout != args.repo_commit:
        raise SystemExit(f"downstream checkout mismatch: {actual_checkout}")
    if subprocess.check_output(
            ["git", "-C", str(args.repo_checkout), "status", "--porcelain"],
            text=True).strip():
        raise SystemExit("downstream VCS candidate checkout is dirty")

    core_receipt = json.loads(
        (site / "jittor-2.0.2.dist-info" / "direct_url.json").read_text())
    compat_receipt = json.loads(
        (site / "jittor_compat-2.0.2.dist-info" / "direct_url.json").read_text())
    if commit_from_receipt(core_receipt) != args.core_commit:
        raise SystemExit(f"installed core VCS commit mismatch: {core_receipt}")
    if commit_from_receipt(compat_receipt) != args.compat_commit:
        raise SystemExit(f"installed compat VCS commit mismatch: {compat_receipt}")

    overlay = Path(install["repo_package_module"]).resolve().parent.parent
    module_rel = "jittor_ms_swift/__init__.py"
    module_path = overlay / module_rel
    record_path = next(overlay.glob("jittor_ms_swift-*.dist-info/RECORD"))
    record_row = next((row for row in csv.reader(record_path.open(newline=""))
                       if row and row[0] == module_rel), None)
    if record_row is None or not record_row[1].startswith("sha256="):
        raise SystemExit("missing hashed downstream module entry in installed RECORD")
    encoded = base64.urlsafe_b64encode(bytes.fromhex(digest(module_path))).decode().rstrip("=")
    if record_row[1] != "sha256=" + encoded or int(record_row[2]) != module_path.stat().st_size:
        raise SystemExit("installed downstream module does not match RECORD")

    regression_log = (out / "gradnorm-compat-regression.log").read_text(errors="replace")
    if "1 passed" not in regression_log:
        raise SystemExit("grad_norm scalar compatibility regression did not pass")

    contract_path = out / "training-contract.json"
    contract = json.loads(contract_path.read_text())
    resolved = contract["resolved_training_args"]
    if resolved.get("logging_steps") != 1 or resolved.get("init_weights") is not True:
        raise SystemExit("training contract does not preserve logging_steps=1 and init_weights=True")
    if resolved.get("torch_dtype") != "bfloat16" or resolved.get("bf16") is not True:
        raise SystemExit("training contract dtype differs from the recorded CUDA-24 run")

    record_check_path = out / "all-record-verification.json"
    record_check = json.loads(record_check_path.read_text())
    record_by_name = {item["distribution"]: item for item in record_check["distributions"]}
    for distribution in ("jittor-2.0.2", "jittor_compat-2.0.2",
                         "jittor_ms_swift-2.0.0.dev1"):
        if record_by_name[distribution]["status"] != "passed":
            raise SystemExit(f"full installed RECORD check failed for {distribution}")

    result = {
        "task": "CUDA-24",
        "slurm_job": "153182",
        "slurm_job_exit": "FAILED 1:0 because the original verifier searched one directory too shallow",
        "public_swift_entry": True,
        "max_steps": max_steps,
        "global_step": step,
        "eval_records": evaluations,
        "early_stop_callback_reason": reason,
        "grad_norm_compat_regression": "1 passed",
        "logging_steps": state.get("logging_steps"),
        "parameter_update_observed": True,
        "lora_b_tensor_count": len(lora_b),
        "lora_b_max_abs": max_abs,
        "checkpoint": str(adapter),
        "installed_vcs": {
            "downstream": repo_receipt,
            "downstream_module_record_sha256": digest(module_path),
            "downstream_record": str(record_path),
            "jittor": core_receipt,
            "jittor_compat": compat_receipt,
        },
        "training_contract": contract,
        "complete_record_verification": {
            "path": str(record_check_path),
            "core_compat_and_downstream_passed": True,
            "other_installed_distribution_results": {
                name: item["status"] for name, item in record_by_name.items()
                if name not in ("jittor-2.0.2", "jittor_compat-2.0.2",
                                "jittor_ms_swift-2.0.0.dev1")
            },
        },
        "model": str(model),
        "trainer_state": str(max(states, key=lambda p: int(
            json.loads(p.read_text()).get("global_step", 0)))),
    }
    result_path = out / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
