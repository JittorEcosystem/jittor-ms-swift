"""CUDA regression gate for PiSSA converted-adapter equivalence.

This test reuses an existing trained checkpoint. It performs a real fresh
FP32 model/adapter load and CUDA forward through diagnose_pissa_reload.py.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_ENV = (
    "C29_DOWNSTREAM",
    "C29_MODEL",
    "C29_OUTPUT_ROOT",
    "C29_CORE_SOURCE_PATH",
    "C29_DIAG_OUTPUT",
)


def test_pissa_converted_adapter_fp32_equivalence():
    missing = [key for key in REQUIRED_ENV if not os.environ.get(key)]
    if missing:
        pytest.skip(f"CUDA-29 existing-checkpoint assets are unavailable: {missing}")

    report_path = Path(os.environ["C29_DIAG_OUTPUT"]).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    script = REPO_ROOT / "tools" / "task_pissa_olora" / "diagnose_pissa_reload.py"
    command = [sys.executable, str(script)]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    report_path.with_suffix(".pytest-subprocess.log").write_text(result.stdout)
    assert result.returncode == 0, f"real CUDA diagnostic failed; see {report_path.with_suffix('.pytest-subprocess.log')}"
    assert report_path.is_file(), "diagnostic did not write its report"

    report = json.loads(report_path.read_text())
    assert report["status"] == "diagnostic_complete"
    assert report["algorithm"] == "pissa"
    assert report["backend"] == "Jittor torch shim, required CUDA"
    assert report["model_dtype"] == "torch.float32"
    assert report["core_commit"] == "507742d6c03fcad9a8609d078811dc5c4f7eea00"
    assert report["swift_commit"] == "ff5128777dd3dc5538f1a95fbcc29442c327d7d2"
    assert report["tf32_settings_at_load"]["matmul_allow_tf32"] is False
    assert report["gpu"].startswith("NVIDIA ")
    assert report["backend_fallback_count"] == 0
    assert report["same_process_reference_shape"] == [1, 29, 151936]

    factor_delta = report["adapter_factor_diagnostics"]["max_abs"]["effective_delta_error_fp32"]
    logits = report["fresh_load_vs_same_process"]
    assert factor_delta <= 1e-6
    assert logits["relative_rms"] <= 1e-5
    assert logits["p99_abs"] <= 1e-4

    # Preserve and explicitly report the legacy max-absolute verdict.
    assert logits["max_abs"] > 1e-4
    assert report["repeat_same_process"]["max_abs"] == 0.0
