"""Execute one downstream-library case in whichever runtime owns ``torch``.

Invoked as a subprocess by ``test_ecosystem_parity.py``::

    python _ecosystem_runner.py <case> <output.npz> [--weights weights.npz]

Without ``--weights`` the runner builds the model, saves its state dict next to
the result and reports the reference numbers.  With ``--weights`` it loads that
exact state before running, so the two runtimes differ only in operator
semantics.  The measured wall time is reported too, because the 2.0 goal asks
for parity *and* for no speed regression.
"""

import argparse
from contextlib import ExitStack, nullcontext
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

# This helper is also launched directly, outside pytest's path bootstrap.
class _test_capability:
    @staticmethod
    def check_accelerator(name, *, backend):
        capability = backend.introspection.capabilities.backend(name)
        if capability.failed:
            raise RuntimeError('Requested accelerator failed: ' + capability.reason)
        return capability

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402




def _activate_package_site():
    raw_site = os.environ.get("JITTOR_ECOSYSTEM_PACKAGE_SITE", "").strip()
    if not raw_site:
        return ""
    site = Path(raw_site).expanduser().resolve()
    if not site.is_dir():
        raise SystemExit(
            "JITTOR_ECOSYSTEM_PACKAGE_SITE is not a directory: {}".format(site)
        )
    site_text = str(site)
    sys.path[:] = [entry for entry in sys.path if entry != site_text]
    sys.path.insert(0, site_text)
    return site_text


def _dependency_report(requirements):
    report = {}
    for name in requirements:
        module = importlib.import_module(name)
        report[name] = {
            "version": str(getattr(module, "__version__", "unknown")),
            "origin": str(Path(getattr(module, "__file__", "")).resolve()),
            "installed_files_sha256": _installed_package_files(module),
        }
    return report


def _installed_package_files(module):
    """Bind installed package bytes, without claiming an upstream identity.

    Hash data and compiled extensions as well as Python sources. A single-file
    dependency must not accidentally enumerate its entire site-packages parent.
    Namespace packages need an explicit multi-root protocol before acceptance.
    """
    filename = getattr(module, "__file__", None)
    if not filename or not Path(filename).is_file():
        raise ValueError("Dependency has no actual installed module file")
    origin = Path(filename).resolve()
    package = origin.parent
    if hasattr(module, "__path__"):
        roots = {Path(path).resolve() for path in module.__path__}
        if roots != {package}:
            raise ValueError("Dependency package has unbound additional search roots")
        paths = sorted(package.rglob("*"))
    else:
        paths = [origin]
    result = {}
    for path in paths:
        if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
            continue
        if path.is_symlink() and path.is_dir():
            raise ValueError("Dependency has an unbound linked package directory")
        if path.is_file():
            result[path.relative_to(package).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _import_torch(runtime):
    """Return the ``torch`` module for the requested runtime.

    Jittor claims the ``torch`` namespace from inside its own import, and it
    refuses to install over a Torch module graph that already exists.  So the
    shim runtime has to import Jittor *first*; importing the deployed ``torch``
    package first would leave a half-initialized module for Jittor to reject.
    """
    if runtime == "jittor":
        os.environ["JITTOR_TORCH_SHIM"] = "1"
        import jittor  # noqa: F401

        import torch

        if getattr(torch, "__name__", None) != "jittor" and not hasattr(
            torch, "_torch_compat_install_context"
        ):
            raise SystemExit("torch did not resolve to the Jittor shim")
        _activate_package_site()
        from protocol_runtime import framework_identity
        framework_identity()
        return torch

    os.environ.pop("JITTOR_TORCH_SHIM", None)
    import torch

    if not hasattr(torch, "_C") or hasattr(torch, "_torch_compat_install_context"):
        raise SystemExit("torch did not resolve to an independent PyTorch")
    _activate_package_site()
    return torch


def _to_device_callable():
    """Move a host-backed tensor onto Jittor's selected accelerator.

    Jittor's global device flag covers tensors it creates itself; a tensor built
    from a host array keeps its host residency, so it must be moved explicitly
    before it can take part in a device-resident graph. Real PyTorch's
    ``from_numpy`` is host-resident for the same reason and the caller moves it.
    """
    def move(tensor):
        cuda = getattr(tensor, "cuda", None)
        return cuda() if callable(cuda) else tensor

    return move


def _select_device(torch, runtime, device, *, policy_stack=None):
    """Keep default placement selected for the caller-owned workload lifetime."""
    if runtime == "jittor":
        import jittor as jt
        if policy_stack is None:
            raise RuntimeError("Jittor device selection requires a caller-owned policy stack")
        if device == "cuda":
            if not _test_capability.check_accelerator("cuda", backend=jt).enabled:
                raise SystemExit("CUDA is unavailable in this Jittor build")
            policy_stack.enter_context(jt.runtime.scope(use_cuda=1))
            # Turning the global device flag on places tensors Jittor *creates*,
            # which is why the CPU branch below can stay identity. It does not
            # relocate a host-backed tensor: `from_numpy` stays host-resident
            # (exactly as real PyTorch's `from_numpy` returns a CPU tensor), and
            # an op that mixes it with a device-resident Parameter fails
            # dispatch_context's same-backend check. Real PyTorch has the same
            # residency and the caller moves it, so move it here too.
            return _to_device_callable()
        elif device == "npu":
            if not _test_capability.check_accelerator("acl", backend=jt).enabled:
                raise SystemExit("ACL is unavailable in this Jittor build")
            policy_stack.enter_context(jt.runtime.scope(use_cuda=1, use_acl=1))
            # Same residency issue as CUDA, but the ACL path is verified on the
            # NPU gate rather than here; leave it identity until it can be run.
            return lambda tensor: tensor
        else:
            policy_stack.enter_context(jt.runtime.scope(use_cuda=0))
        return lambda tensor: tensor
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable in this PyTorch build")
        return lambda tensor: tensor.cuda()
    if device == "npu":
        try:
            importlib.import_module("torch_npu")
        except ImportError as error:
            raise SystemExit("torch_npu is unavailable: {}".format(error))
        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_available():
            raise SystemExit("NPU is unavailable in this PyTorch build")
        return lambda tensor: tensor.to("npu")
    return lambda tensor: tensor




def _backend_report(runtime):
    if runtime == "jittor":
        import jittor as jt

        return {
            "has_acl": bool(_test_capability.check_accelerator('acl', backend=jt).enabled),
            "use_acl": bool(_test_capability.check_accelerator("acl", backend=jt).enabled
                            and jt.introspection.policy.runtime.use_cuda),
            "use_cuda": bool(jt.introspection.policy.runtime.use_cuda),
        }
    return {}


def _runtime_conditions(torch, tf32):
    affinity = []
    if hasattr(os, "sched_getaffinity"):
        affinity = sorted(os.sched_getaffinity(0))
    get_threads = getattr(torch, "get_num_threads", None)
    return {
        "affinity": affinity,
        "runtime_threads": int(get_threads()) if callable(get_threads) else None,
        "thread_env": {
            name: os.environ.get(name, "")
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "OPENBLAS_NUM_THREADS")
        },
        "precision": tf32,
    }


def _configure_tf32(torch, device):
    enabled = os.environ.get("JITTOR_ECOSYSTEM_TF32", "1").strip().lower()
    enabled = enabled not in ("", "0", "false", "no", "off")
    benchmark = os.environ.get("JITTOR_ECOSYSTEM_CUDNN_BENCHMARK", "0").strip().lower()
    benchmark = benchmark not in ("", "0", "false", "no", "off")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = enabled
        torch.backends.cudnn.allow_tf32 = enabled
        torch.backends.cudnn.benchmark = benchmark
        set_precision = getattr(torch, "set_float32_matmul_precision", None)
        if callable(set_precision):
            set_precision("high" if enabled else "highest")
    # Each runtime reports its own switches back, which is the comparison that
    # means something: on both sides these read the policy the runtime's own
    # ops execute with -- for Jittor the frontend-owned tier that every op it
    # builds captures at construction, not a value parked beside an unaffected
    # library call. The tier string is reported alongside the booleans because
    # "tf32 on" is three states in torch, and two runtimes can agree on the
    # boolean while one accumulates in bfloat16.
    get_precision = getattr(torch, "get_float32_matmul_precision", None)
    return {
        "matmul": bool(torch.backends.cuda.matmul.allow_tf32) if device == "cuda" else False,
        "cudnn": bool(torch.backends.cudnn.allow_tf32) if device == "cuda" else False,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if device == "cuda" else False,
        "matmul_precision": get_precision() if callable(get_precision) else "",
    }


def _synchronize(torch, runtime, device):
    # Jittor is lazy on every device: without a sync the timed step only pays
    # for the values it fetches, and the pending backward graph is discarded by
    # the next ``zero_grad``. PyTorch only needs the CUDA queue drained.
    if runtime == "jittor":
        import jittor as jt

        jt.sync_all(device != "cpu")
    elif device == "cuda":
        torch.cuda.synchronize()
    elif device == "npu":
        torch.npu.synchronize()
