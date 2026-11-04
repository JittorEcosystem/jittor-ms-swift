"""Explicit local-asset adapter for two official Swift SFT snapshot tests.

The upstream test functions remain unchanged. This pytest plugin replaces only
their unavailable remote model/data configuration with CUDA-26's cached local
Qwen2 Base model and approved four-row fixture. The adaptation is reported in
test-acceptance-audit.json; it is not an unmodified official-test acceptance.
"""

import json
import importlib.metadata as metadata
import builtins
import os
from pathlib import Path
import subprocess
import sys

import pytest


TASK = Path(os.environ["CUDA26_TASK_DIR"])
MODEL = Path(os.environ["CUDA26_MODEL_DIR"])
TRAIN = TASK / "input/train.jsonl"
EVAL = TASK / "input/eval.jsonl"
VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES")
_original_sft_main = None
_last_result = None
_runtime = None
_observer_installed = False


def _config_adapter(item_name, original):
    def adapted(*args, **kwargs):
        global _last_result
        kwargs.update({
            "model": str(MODEL),
            "dataset": [str(TRAIN)],
            "split_dataset_ratio": 0.0,
            "max_steps": 1,
            "save_steps": 1,
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "num_train_epochs": 1,
            "do_train": True,
            "dataset_num_proc": 1,
            "report_to": "none",
            "torch_dtype": "float32",
            "fp16": False,
            "bf16": False,
            "output_dir": str(TASK / "runs" / os.environ["CUDA26_TEST_RUN_NAME"] / item_name),
        })
        if item_name.endswith("test_predict_with_generate"):
            kwargs.update({
                "val_dataset": str(EVAL),
                "eval_strategy": "steps",
                "eval_steps": 1,
                "eval_metric": "nlg",
                "predict_with_generate": True,
                "max_new_tokens": 8,
                "packing": False,
                "attn_impl": "sdpa",
            })
        # The official function sets CUDA_VISIBLE_DEVICES='0,1'. Restore the
        # scheduler allocation so this one-GPU test cannot see an unallocated GPU.
        if VISIBLE_DEVICES:
            os.environ["CUDA_VISIBLE_DEVICES"] = VISIBLE_DEVICES
        result = original(*args, **kwargs)
        _last_result = result
        return result

    return adapted


def pytest_runtest_setup(item):
    global _original_sft_main, _last_result, _runtime, _observer_installed
    if item.name not in {"test_lora_sft_minimal", "test_predict_with_generate"}:
        return
    _last_result = None
    _runtime = None

    repo = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(repo / "tools/training"), str(repo / "tools")]
    from _ecosystem_runner import _import_torch
    from protocol_runtime import framework_identity, validate_framework_identity
    from upstream_inventory import check, verify_installed

    check()

    compatibility = json.loads((repo / "compatibility.json").read_text())
    expected_core = compatibility["framework_source_commit"]
    for name in ("jittor", "jittor-compat"):
        direct_url = json.loads(metadata.distribution(name).read_text("direct_url.json") or "{}")
        actual = direct_url.get("vcs_info", {}).get("commit_id")
        assert actual == expected_core, f"{name} installed VCS commit mismatch: {actual}"

    torch = _import_torch("jittor")
    import jittor as jt

    identity = framework_identity()
    validate_framework_identity(identity, expected_core)
    scope = jt.runtime.scope(use_cuda=1, backend_fallback="error")
    scope.__enter__()
    _runtime = {"jittor": jt, "scope": scope}
    probe = torch.ones(2, device="cuda").sum()
    if hasattr(probe, "sync"):
        probe.sync()
    assert isinstance(probe, jt.Var) and probe.location() == "device" and float(probe.item()) == 2
    fallback_before = int(jt.core.backend_fallback_count())
    import swift

    swift_root = Path(swift.__file__).resolve().parent
    swift_payload = verify_installed(swift_root)
    if not _observer_installed:
        from cuda26_observer import install as install_observer
        install_observer()
        _observer_installed = True

    _runtime = {
        "repo": repo,
        "torch": torch,
        "jittor": jt,
        "scope": scope,
        "fallback_before": fallback_before,
        "core_commit": expected_core,
        "framework_identity": identity,
        "swift_root": swift_root,
        "swift_payload": swift_payload,
        "swift_version": metadata.version("ms-swift"),
        "swift_upstream_commit": compatibility["upstream_commit"],
        "repo_commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        "test_nodeid": item.nodeid,
    }

    sft_args = swift.SftArguments
    original_sft_main = swift.sft_main
    _runtime["swift"] = swift
    _runtime["original_sft_args"] = sft_args
    _runtime["original_sft_main"] = original_sft_main
    _runtime["original_infer_main"] = swift.infer_main
    swift.SftArguments = _config_adapter(item.name, sft_args)

    def capture_result(*args, **kwargs):
        global _last_result
        result = original_sft_main(*args, **kwargs)
        _last_result = result
        return result

    swift.sft_main = capture_result
    if item.name == "test_lora_sft_minimal":
        original_infer_main = swift.infer_main

        def scripted_infer(*args, **kwargs):
            original_input = builtins.input
            scripted_inputs = iter(("Translate hello to Chinese.", "exit"))
            builtins.input = lambda *_a, **_kw: next(scripted_inputs)
            try:
                return original_infer_main(*args, **kwargs)
            finally:
                builtins.input = original_input

        swift.infer_main = scripted_infer


def pytest_runtest_teardown(item, nextitem):
    if item.name not in {"test_lora_sft_minimal", "test_predict_with_generate"}:
        return
    if _runtime is None:
        return
    try:
        if not getattr(item, "_cuda26_call_passed", False):
            return
        assert isinstance(_last_result, dict), "official SFT test returned no result mapping"
        checkpoint = Path(_last_result["last_model_checkpoint"])
        assert checkpoint.is_dir(), f"missing saved checkpoint: {checkpoint}"
        if item.name.endswith("test_predict_with_generate"):
            prediction_path = checkpoint / "predict.jsonl"
            assert prediction_path.is_file(), "generation test produced no predict.jsonl"
            predictions = [json.loads(line) for line in prediction_path.read_text().splitlines() if line.strip()]
            assert len(predictions) == 1 and predictions[0].get("response", "").strip()
            state = json.loads((checkpoint / "trainer_state.json").read_text())
            metrics = [entry for entry in state.get("log_history", []) if "eval_rouge-l" in entry]
            assert metrics, "generated evaluation did not record eval_rouge-l"
        _runtime["jittor"].sync_all()
        fallback_after = int(_runtime["jittor"].core.backend_fallback_count())
        assert fallback_after == _runtime["fallback_before"], "Jittor fallback counter changed"
        from upstream_inventory import verify_installed
        assert verify_installed(_runtime["swift_root"]) == _runtime["swift_payload"]
        report_path = TASK / "runs" / os.environ["CUDA26_TEST_RUN_NAME"] / (item.name + ".runtime.json")
        report_path.write_text(json.dumps({
            **{key: str(value) if isinstance(value, Path) else value for key, value in _runtime.items()
            if key not in {"torch", "jittor", "scope", "swift_root", "swift", "original_sft_args", "original_sft_main", "original_infer_main"}},
            "device": _runtime["torch"].cuda.get_device_name(),
            "fallback_after": fallback_after,
            "checkpoint": str(checkpoint),
            "status": "passed",
        }, ensure_ascii=False, indent=2) + "\n")
    finally:
        if "swift" in _runtime:
            _runtime["swift"].SftArguments = _runtime["original_sft_args"]
            _runtime["swift"].sft_main = _runtime["original_sft_main"]
            _runtime["swift"].infer_main = _runtime["original_infer_main"]
        _runtime["scope"].__exit__(None, None, None)
        globals()["_runtime"] = None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call":
        item._cuda26_call_passed = report.passed


def pytest_unconfigure(config):
    if _runtime is not None:
        try:
            _runtime["scope"].__exit__(None, None, None)
        except Exception:
            pass
