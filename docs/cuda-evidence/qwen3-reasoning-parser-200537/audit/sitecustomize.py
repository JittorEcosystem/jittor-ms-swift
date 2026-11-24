"""Passive process-start audit for strict reasoning-parser inference runs.

This hook does not import Jittor or Torch, change environment variables, alter
fallback counters, retry exits, or perform a cache warm-up. It records the
process-start policy and observes the complete diagnostics ledger at exit.
"""
import atexit
import hashlib
import json
import os
from pathlib import Path
import sys

def _abort(message):
    sys.stderr.write("Parser startup audit abort: " + message + "\n")
    sys.stderr.flush()
    os._exit(78)

if os.environ.get("JITTOR_TORCH_ALLOW_STUB") != "0":
    _abort("strict process-start zero-fallback env missing")
if os.environ.get("JITTOR_TORCH_SHIM") != "1":
    _abort("shim must be enabled from process start")
if "jittor" in sys.modules:
    _abort("Jittor was imported before passive startup audit")

_expected = (Path(os.environ["BERT_COMPAT_SOURCE"]) / "compat" / "diagnostics.py").resolve()
_strict_at_start = os.environ.get("JITTOR_TORCH_ALLOW_STUB")
_shim_at_start = os.environ.get("JITTOR_TORCH_SHIM")
_compat_root_at_start = os.environ.get("JITTOR_COMPAT_ROOT")
if not _compat_root_at_start or not Path(_compat_root_at_start).is_absolute():
    _abort("absolute JITTOR_COMPAT_ROOT required at process start")
if not (_compat_root_at_start and (Path(_compat_root_at_start) / "compat" / "__init__.py").is_file()):
    _abort("JITTOR_COMPAT_ROOT does not contain compat/__init__.py")


def _record():
    run = Path(os.environ["BERT_RUN_DIR"])
    name = os.environ.get("BERT_DIAG_NAME", "startup")
    diagnostics = sys.modules.get("jittor.compat.diagnostics")
    policy = sys.modules.get("jittor.compat.stub_policy")
    jittor = sys.modules.get("jittor")
    allow_stub = None
    if policy is not None:
        try:
            allow_stub = bool(policy.allow_stub())
        except BaseException as exc:
            allow_stub = {"error": type(exc).__name__ + ": " + str(exc)}
    records = diagnostics.records() if diagnostics is not None else []
    counts = diagnostics.counts() if diagnostics is not None else {}
    torch = sys.modules.get("torch")
    jittor_use_cuda = None
    try:
        if jittor is not None:
            jittor_use_cuda = int(jittor.flags.use_cuda)
    except BaseException as exc:
        jittor_use_cuda = {"error": type(exc).__name__ + ": " + str(exc)}
    cuda_available = None
    cuda_count = None
    cuda_current_device = None
    cuda_device_name = None
    torch_file = getattr(torch, "__file__", None)
    try:
        if torch is not None:
            cuda_available = bool(torch.cuda.is_available())
            cuda_count = int(torch.cuda.device_count())
            if cuda_available and cuda_count:
                cuda_current_device = int(torch.cuda.current_device())
                cuda_device_name = torch.cuda.get_device_name(cuda_current_device)
    except BaseException as exc:
        cuda_available = {"error": type(exc).__name__ + ": " + str(exc)}
    frontend = sys.modules.get("jittor.compat.torch.frontend")
    frontend_file = getattr(frontend, "__file__", None)
    frontend_sha256 = hashlib.sha256(Path(frontend_file).read_bytes()).hexdigest() if frontend_file and Path(frontend_file).is_file() else None
    data = {
        "pid": os.getpid(),
        "diag_name": name,
        "strict_env_at_process_start": _strict_at_start,
        "strict_env_at_process_exit": os.environ.get("JITTOR_TORCH_ALLOW_STUB"),
        "shim_env_at_process_start": _shim_at_start,
        "shim_env_at_process_exit": os.environ.get("JITTOR_TORCH_SHIM"),
        "compat_root_at_process_start": _compat_root_at_start,
        "jittor_module_loaded_by_exit": jittor is not None,
        "jittor_file": getattr(jittor, "__file__", None),
        "diagnostics_module_loaded_by_exit": diagnostics is not None,
        "diagnostics_expected_source": str(_expected),
        "diagnostics_module_source_at_exit": getattr(diagnostics, "__file__", None),
        "diagnostics_source_matches_expected": (
            str(Path(diagnostics.__file__).resolve()) == str(_expected)
            if diagnostics is not None and getattr(diagnostics, "__file__", None) else None
        ),
        "allow_stub": allow_stub,
        "allow_stub_policy_loaded": policy is not None,
        "jittor_use_cuda": jittor_use_cuda,
        "torch_file": torch_file,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_count,
        "cuda_current_device": cuda_current_device,
        "cuda_device_name": cuda_device_name,
        "frontend_file": frontend_file,
        "frontend_sha256": frontend_sha256,
        "swallowed_counts": {str(k): v for k, v in counts.items()},
        "swallowed_records": [
            {"what": r.what, "exception": r.exception, "message": r.message,
             "hint": r.hint, "stack": r.stack} for r in records
        ],
    }
    path = run / f"{name}-process-start-audit-{os.getpid()}.json"
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    if diagnostics is not None:
        compat_data = {
            "process_id": os.getpid(),
            "torch_allow_stub_env": os.environ.get("JITTOR_TORCH_ALLOW_STUB"),
            "torch_file": torch_file,
            "cuda_available": cuda_available,
            "cuda_device_count": cuda_count,
            "cuda_current_device": cuda_current_device,
            "cuda_device_name": cuda_device_name,
            "allow_stub": allow_stub,
            "swallowed_counts": {str(k): v for k, v in counts.items()},
            "compat_source_commit": os.environ.get("BERT_COMPAT_SOURCE_COMMIT"),
            "frontend_file": frontend_file,
            "frontend_sha256": frontend_sha256,
        }
        if isinstance(cuda_available, dict):
            compat_data["diagnostic_error"] = cuda_available["error"]
        out = run / (name + "-compat-diagnostics.json")
        out.write_text(json.dumps(compat_data, sort_keys=True, indent=2) + "\n")


atexit.register(_record)
