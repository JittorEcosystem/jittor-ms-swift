"""Integration over CUDA-24's retained output and actual installed downstream package.

This validates an existing run receipt; it does not train or load the model.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def _required_path(name):
    value = os.environ.get(name)
    assert value, f"missing {name}"
    path = Path(value).resolve()
    assert path.exists(), f"missing {name}: {path}"
    return path


def _commit(receipt):
    return receipt.get("vcs_info", {}).get("commit_id")


def test_cuda24_retained_early_stop_output_and_installed_package():
    root = Path(os.environ["CUDA24_ROOT"]).resolve()
    out = _required_path("CUDA24_OUT")
    model = _required_path("CUDA24_MODEL")
    site = _required_path("CUDA24_SITE")
    overlay = _required_path("CUDA24_OVERLAY")
    repo_checkout = _required_path("CUDA24_REPO_CHECKOUT")
    verifier_path = _required_path("CUDA24_VERIFIER")
    expected_repo = os.environ["CUDA24_REPO_COMMIT"]
    expected_compat = os.environ["CUDA24_COMPAT_COMMIT"]
    expected_core = os.environ["CUDA24_CORE_COMMIT"]

    # Assert we are testing the actual installed new-repository overlay.
    import jittor_ms_swift
    from importlib import metadata as md
    module = Path(jittor_ms_swift.__file__).resolve()
    assert module == (overlay / "jittor_ms_swift" / "__init__.py").resolve()
    package_receipt = json.loads(md.distribution("jittor-ms-swift").read_text("direct_url.json"))
    assert _commit(package_receipt) == expected_repo
    assert jittor_ms_swift.check_versions() == jittor_ms_swift.RECIPE

    # Load the task's already-reviewed verifier against immutable run outputs.
    spec = importlib.util.spec_from_file_location("cuda24_verify_early_stop", verifier_path)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    old_argv = sys.argv
    sys.argv = [str(verifier_path), str(out), str(model), str(site),
                expected_repo, expected_compat, expected_core, str(repo_checkout)]
    try:
        import jittor as jt
        before = int(jt.core.backend_fallback_count())
        with jt.runtime.scope(backend_fallback="error"):
            verifier.main()
        after = int(jt.core.backend_fallback_count())
    finally:
        sys.argv = old_argv
    assert after == before, f"fallback count changed during receipt verification: {before} -> {after}"

    result = json.loads((out / "result.json").read_text())
    state = json.loads(Path(result["trainer_state"]).read_text())
    assert result["slurm_job"] == "153182"
    assert result["slurm_job_exit"].startswith("FAILED 1:0")
    assert result["global_step"] == 3 and result["max_steps"] == 12
    eval_records = result["eval_records"]
    assert len(eval_records) == 3
    assert [entry["step"] for entry in eval_records] == [1, 2, 3]
    assert eval_records[-1]["eval_loss"] == eval_records[-2]["eval_loss"]
    assert result["early_stop_callback_reason"] == (
        "Training stop because of eval metric is stable at step 3")
    assert result["parameter_update_observed"] is True
    assert result["lora_b_tensor_count"] == 196
    assert result["lora_b_max_abs"] > 0
    assert state["global_step"] == 3

    # Verify the concrete installed distribution identities independently too.
    dist_dir = overlay / "jittor_ms_swift-2.0.0.dev1.dist-info"
    assert _commit(json.loads((dist_dir / "direct_url.json").read_text())) == expected_repo
    assert _commit(json.loads((site / "jittor-2.0.2.dist-info/direct_url.json").read_text())) == expected_core
    assert _commit(json.loads((site / "jittor_compat-2.0.2.dist-info/direct_url.json").read_text())) == expected_compat
    callback = site / "swift/callbacks/early_stop.py"
    callback_hash = hashlib.sha256(callback.read_bytes()).hexdigest()
    assert callback_hash == "bf64454942415ff3668e318f37426bbbca1a45ca7a68d1b470bee7ed0a0ad308"
    print(json.dumps({
        "evidence_kind": "existing-run-output-integration; no retraining",
        "slurm_training_job": result["slurm_job"],
        "training_job_exit": result["slurm_job_exit"],
        "global_step": result["global_step"],
        "max_steps": result["max_steps"],
        "eval_count": len(eval_records),
        "callback_reason": result["early_stop_callback_reason"],
        "parameter_update_observed": result["parameter_update_observed"],
        "new_repository_commit": expected_repo,
        "core_commit": expected_core,
        "compat_commit": expected_compat,
        "swift_callback_sha256": callback_hash,
        "verification_fallback_count_before": before,
        "verification_fallback_count_after": after,
        "historical_training_fallback_count": "not recorded by job 153182; not inferred",
    }, sort_keys=True))
