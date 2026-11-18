"""New downstream Adapter tests; not unchanged official Swift test nodes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def launch(backend, phase, directory, saved=None):
    assert os.environ.get("SLURMD_NODENAME"), "real Slurm compute node required"
    python = os.environ["ADAPTER_CANDIDATE" if backend == "jittor" else "ADAPTER_ORACLE"]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("JITTOR_TORCH_SHIM", None)
    env.pop("JITTOR_TORCH_INDEPENDENT", None)
    command = [python, str(ROOT / "tools/task_adapter_tuner/worker.py"), backend, phase, str(directory)]
    if saved is not None:
        command += ["--saved", str(saved)]
    result = subprocess.run(command, env=env, capture_output=True, timeout=1200)
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.with_suffix(".stdout").write_bytes(result.stdout)
    directory.with_suffix(".stderr").write_bytes(result.stderr)
    directory.with_suffix(".command.json").write_text(json.dumps({"argv": command, "exit_code": result.returncode}, indent=2))
    assert result.returncode == 0, (result.stdout + result.stderr)[-14000:].decode(errors="replace")
    report = json.loads((directory / "runtime.json").read_text())
    assert report["status"] == "passed"
    assert report["backend"] == backend and report["phase"] == phase
    assert report["model_devices"] == ["cuda:0"]
    if backend == "jittor":
        assert report["fallback_after"] == report["fallback_before"] == report["fallback_at_exit"]
    for file, key in [("observations.npz", "arrays_sha256"), ("placement.json", "placement_sha256")]:
        assert hashlib.sha256((directory / file).read_bytes()).hexdigest() == report[key]
    return report


def run_root(node):
    if not os.environ.get("ADAPTER_RUN"):
        pytest.skip("Adapter CUDA regression requires explicit task environment")
    directory = Path(os.environ["ADAPTER_RUN"]) / node
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def test_qwen2_adapter_activation_and_saved_state_reuse():
    import numpy as np

    directory = run_root("activation")
    saved = launch("jittor", "save", directory / "save")
    loaded = launch("jittor", "reload", directory / "reload", directory / "save/saved")
    assert saved["pid"] != loaded["pid"]
    assert saved["adapter_hash_before"] == loaded["adapter_hash_before"]
    assert saved["base_hash_before"] == loaded["base_hash_before"]
    assert saved["saved_files"]
    with np.load(directory / "save/observations.npz") as before, np.load(directory / "reload/observations.npz") as after:
        np.testing.assert_allclose(before["active"], after["active"], atol=1e-5, rtol=1e-5)


def test_public_adapter_trainer_one_step_from_reused_weights():
    import numpy as np

    directory = run_root("trainer")
    native_directory = directory / "native"
    reference = os.environ.get("ADAPTER_NATIVE_REFERENCE")
    if reference:
        native_directory = Path(reference)
        manifest = json.loads((ROOT / "tools/task_adapter_tuner/native-reference-manifest.json").read_text())
        for name, expected in manifest["files_sha256"].items():
            assert hashlib.sha256((native_directory / name).read_bytes()).hexdigest() == expected, name
        native = json.loads((native_directory / "runtime.json").read_text())
        assert native["status"] == "passed" and native["backend"] == "torch" and native["phase"] == "train"
        assert native["global_step"] == native["optimizer_steps"] == 1
        assert native["updated_parameters"] == 96 and native["model_devices"] == ["cuda:0"]
        assert native["installations_before"] == native["installations_after"]
        assert native["base_hash_before"] == native["base_hash_after"]
        (directory / "reused-native-reference.json").write_text(json.dumps({
            "source_directory": str(native_directory), "source_job": native["job_id"],
            "source_step": native["step_id"], "files_sha256": manifest["files_sha256"],
            "scope": "reuse original independent native one-step observations; not rerun in current step",
        }, indent=2) + "\n")
    else:
        native = launch("torch", "train", native_directory)
    candidate = launch("jittor", "train", directory / "candidate")
    assert native["initial_parameter_sha256"] == candidate["initial_parameter_sha256"]
    assert native["model_sha256"] == candidate["model_sha256"]
    assert native["historical_arrays_sha256"] == candidate["historical_arrays_sha256"]
    assert native["trainable_names"] == candidate["trainable_names"]
    assert len(native["trainable_names"]) == 96
    comparison = {}
    with np.load(native_directory / "observations.npz") as ref, np.load(directory / "candidate/observations.npz") as actual:
        assert set(ref.files) == set(actual.files)
        assert len([k for k in ref.files if k.startswith("grad/")]) == 96
        assert len([k for k in ref.files if k.startswith("param/")]) == 96
        for key in ref.files:
            x, y = ref[key], actual[key]
            assert x.shape == y.shape, key
            assert np.isfinite(x).all() and np.isfinite(y).all(), key
            assert np.array_equal(x == 0, y == 0), "zero mask: " + key
            if key.startswith(("input/", "trainer_input/")):
                np.testing.assert_array_equal(x, y)
            difference = np.abs(x - y)
            absolute = float(difference.max())
            scale = max(float(np.abs(x).max()), 1e-6)
            limit = 0.02 if key.startswith("grad/") else 0.005
            comparison[key] = {"max_abs": absolute, "scaled_max": absolute / scale,
                               "relative_l2": float(np.linalg.norm(x - y) / max(float(np.linalg.norm(x)), 1e-12)),
                               "threshold": limit}
    (directory / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    assert all(v["scaled_max"] <= v["threshold"] for v in comparison.values()), comparison
