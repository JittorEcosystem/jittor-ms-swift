"""Verify the pinned offline CuPy provider and exercise its CUDA SVD path."""
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
from urllib.parse import unquote, urlparse


WHEELS = {
    "cupy-cuda12x": ("cupy-cuda12x", "13.6.0", "cupy_cuda12x-13.6.0-cp311-cp311-manylinux2014_x86_64.whl",
                     "77ba6745a130d880c962e687e4e146ebbb9014f290b0a80dbc4e4634eb5c3b48"),
    "fastrlock": ("fastrlock", "0.8.3", "fastrlock-0.8.3-cp311-cp311-manylinux_2_5_x86_64.manylinux1_x86_64.manylinux_2_28_x86_64.whl",
                  "04bb5eef8f460d13b8c0084ea5a9d3aab2c0573991c880c0a34a56bb14951d30"),
}


def verify_cupy_cuda():
    wheel_root = Path(os.environ["C29_CUPY_WHEEL_ROOT"]).resolve()
    installs = {}
    for key, (distribution, version, filename, sha256) in WHEELS.items():
        wheel = wheel_root / filename
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != sha256:
            raise RuntimeError(f"offline CuPy provider wheel hash changed: {wheel}")
        dist = metadata.distribution(distribution)
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        parsed = urlparse(direct.get("url", ""))
        if dist.version != version or parsed.scheme != "file" or Path(unquote(parsed.path)).resolve() != wheel:
            raise RuntimeError(f"{distribution} was not installed from the pinned local wheel: {dist.version}, {direct}")
        installs[key] = {"version": dist.version, "wheel": str(wheel), "sha256": sha256, "direct_url": direct}

    import numpy as np
    import cupy as cp
    if Path(np.__file__).resolve() != Path(metadata.distribution("numpy").locate_file("numpy/__init__.py")).resolve():
        raise RuntimeError("active NumPy module is not owned by the pinned task wheel")
    if Path(cp.__file__).resolve() != Path(metadata.distribution("cupy-cuda12x").locate_file("cupy/__init__.py")).resolve():
        raise RuntimeError("active CuPy module is not owned by the pinned task wheel")
    device_count = int(cp.cuda.runtime.getDeviceCount())
    if device_count != 1:
        raise RuntimeError(f"expected exactly one allocated CUDA device for CuPy, got {device_count}")
    matrix = cp.asarray([[1.0, 2.0, -1.0, 0.5], [0.0, -2.0, 3.0, 1.0], [4.0, 1.0, 0.5, -3.0]], dtype=cp.float32)
    u, singular, vh = cp.linalg.svd(matrix, full_matrices=False)
    error = float(cp.max(cp.abs((u * singular[None, :]) @ vh - matrix)).item())
    cp.cuda.get_current_stream().synchronize()
    if not np.isfinite(error) or error > 1e-4:
        raise RuntimeError(f"CuPy CUDA SVD reconstruction failed: max_abs={error}")
    return {
        "status": "passed",
        "numpy_version": np.__version__,
        "cupy_version": cp.__version__,
        "cuda_runtime": int(cp.cuda.runtime.runtimeGetVersion()),
        "device_count": device_count,
        "probe_shape": list(matrix.shape),
        "svd_max_abs_reconstruction_error": error,
        "installs": installs,
    }
