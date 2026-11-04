"""Bounded, no-training diagnostics for an existing PiSSA checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def error_metrics(actual, reference):
    if actual.shape != reference.shape:
        raise ValueError(f"logit shape mismatch: actual={actual.shape}, reference={reference.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("logits contain non-finite values")
    diff = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    flat = diff.ravel()
    normalized = flat / (1e-4 + 1e-4 * np.abs(reference.astype(np.float64)).ravel())
    return {
        "max_abs": float(flat.max()),
        "rms_abs": float(np.sqrt(np.mean(flat ** 2))),
        "p50_abs": float(np.percentile(flat, 50)),
        "p95_abs": float(np.percentile(flat, 95)),
        "p99_abs": float(np.percentile(flat, 99)),
        "p99_9_abs": float(np.percentile(flat, 99.9)),
        "relative_rms": float(np.sqrt(np.mean(flat ** 2)) / max(float(np.sqrt(np.mean(reference.astype(np.float64) ** 2))), 1e-12)),
        "max_scaled_error_at_atol1e-4_rtol1e-4": float(normalized.max()),
    }


def factor_diagnostics(output_dir):
    output_dir = Path(output_dir)
    paths = {
        "initial": output_dir / "initial_model" / "adapter_model.safetensors",
        "trained": output_dir / "checkpoint-3" / "adapter_model.safetensors",
        "converted": output_dir / "checkpoint-3" / "converted" / "default" / "adapter_model.safetensors",
    }
    arrays = {}
    for name, path in paths.items():
        with safe_open(path, framework="np") as f:
            arrays[name] = {key: f.get_tensor(key) for key in f.keys()}
    keys = [k for k in arrays["converted"] if k.endswith("lora_A.weight")]
    maxima = {"factor_concat_error": 0.0, "effective_delta_error_fp32": 0.0, "effective_delta_error_fp64": 0.0}
    rms = {"effective_delta_error_fp32": 0.0, "effective_delta_error_fp64": 0.0}
    count = 0
    for akey in keys:
        bkey = akey.replace("lora_A.weight", "lora_B.weight")
        a0, b0 = arrays["initial"][akey], arrays["initial"][bkey]
        a3, b3 = arrays["trained"][akey], arrays["trained"][bkey]
        ac, bc = arrays["converted"][akey], arrays["converted"][bkey]
        cat_a = np.concatenate([a3, -a0], axis=0)
        cat_b = np.concatenate([b3, b0], axis=1)
        maxima["factor_concat_error"] = max(
            maxima["factor_concat_error"], float(np.max(np.abs(ac - cat_a))), float(np.max(np.abs(bc - cat_b)))
        )
        # Both native and converted adapter configs have alpha/r = 2.
        native32 = 2.0 * (b3 @ a3 - b0 @ a0)
        converted32 = 2.0 * (bc @ ac)
        diff32 = converted32 - native32
        if not np.isfinite(diff32).all():
            raise ValueError(f"non-finite effective adapter delta for {akey}")
        maxima["effective_delta_error_fp32"] = max(maxima["effective_delta_error_fp32"], float(np.max(np.abs(diff32))))
        rms["effective_delta_error_fp32"] += float(np.sum(diff32.astype(np.float64) ** 2))
        native64 = 2.0 * (b3.astype(np.float64) @ a3.astype(np.float64) - b0.astype(np.float64) @ a0.astype(np.float64))
        converted64 = 2.0 * (bc.astype(np.float64) @ ac.astype(np.float64))
        diff64 = converted64 - native64
        maxima["effective_delta_error_fp64"] = max(maxima["effective_delta_error_fp64"], float(np.max(np.abs(diff64))))
        rms["effective_delta_error_fp64"] += float(np.sum(diff64 ** 2))
        count += diff32.size
    rms = {k: (v / count) ** 0.5 for k, v in rms.items()}
    return {
        "adapter_files": {k: {"path": str(v), "sha256": sha(v), "bytes": v.stat().st_size} for k, v in paths.items()},
        "target_layer_count": len(keys),
        "formula_tested": "converted=[B_train,B_init] @ [A_train;-A_init], scale=2; native effective delta=2*(B_train@A_train-B_init@A_init)",
        "max_abs": maxima,
        "rms_abs": rms,
    }


def main():
    repo = Path(os.environ["C29_DOWNSTREAM"]).resolve()
    root = Path(os.environ["C29_OUTPUT_ROOT"]).resolve()
    expected_path = root / "evidence" / "final-logits.npz"
    probe_path = root / "evidence" / "probe-inputs.npz"
    output_dir = root / "output"
    adapter = output_dir / "checkpoint-3" / "converted" / "default"
    for subdir in ("tools/training", "tools/task_pissa_olora"):
        sys.path.insert(0, str(repo / subdir))
    from runtime_identity import framework_identity, import_torch_shim, validate_framework_identity
    expected_core = json.loads((repo / "compatibility.json").read_text())["framework_source_commit"]
    source_root = Path(os.environ["C29_CORE_SOURCE_PATH"]).resolve()
    torch, jt = import_torch_shim()
    import jittor.compat as compat
    identity = framework_identity(jt, compat, expected_core, source_root)
    from peft import PeftModel
    from swift.model import get_model_processor

    expected = np.load(expected_path, allow_pickle=False)["logits"]
    probe_data = np.load(probe_path, allow_pickle=False)
    with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
        base, _ = get_model_processor(
            os.environ["C29_MODEL"], load_model=True, download_model=False,
            task_type="causal_lm", torch_dtype=torch.float32,
        )
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
        model.eval()
        inputs = {k: torch.tensor(probe_data[k], device="cuda", dtype=torch.long) for k in probe_data.files}
        tf32_state = {
            "matmul_allow_tf32": getattr(getattr(torch.backends.cuda, "matmul", None), "allow_tf32", None),
            "cudnn_allow_tf32": getattr(torch.backends.cudnn, "allow_tf32", None),
            "float32_matmul_precision": torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None,
        }

        def run_logits():
            with torch.no_grad():
                value = model(**inputs).logits
            jt.sync_all()
            return value.detach().float().cpu().numpy()

        logits_a = run_logits()
        logits_b = run_logits()
        np.savez_compressed(Path(os.environ["C29_DIAG_OUTPUT"]).with_name("fresh-logits.npz"), logits=logits_a)
        report = {
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "algorithm": "pissa",
            "backend": "Jittor torch shim, required CUDA",
            "gpu": torch.cuda.get_device_name(),
            "model_dtype": str(next(model.parameters()).dtype),
            "adapter_path": str(adapter),
            "core_commit": expected_core,
            "swift_commit": json.loads((repo / "compatibility.json").read_text())["upstream_commit"],
            "downstream_commit": __import__("subprocess").check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
            "probe_inputs_sha256": sha(probe_path),
            "same_process_reference_logits_sha256": sha(expected_path),
            "fresh_process_logits_sha256": sha(Path(os.environ["C29_DIAG_OUTPUT"]).with_name("fresh-logits.npz")),
            "same_process_reference_shape": list(expected.shape),
            "same_process_reference_rms": float(np.sqrt(np.mean(expected.astype(np.float64) ** 2))),
            "tf32_settings_at_load": tf32_state,
            "fresh_load_vs_same_process": error_metrics(logits_a, expected),
            "repeat_same_process": error_metrics(logits_b, logits_a),
            "adapter_factor_diagnostics": factor_diagnostics(output_dir),
            "status": "diagnostic_complete",
        }
        backend_cuda = getattr(torch.backends.cuda, "matmul", None)
        if backend_cuda is not None and hasattr(backend_cuda, "allow_tf32"):
            original_tf32 = backend_cuda.allow_tf32
            try:
                backend_cuda.allow_tf32 = True
                logits_tf32 = run_logits()
                report["tf32_enabled_probe_vs_same_process"] = error_metrics(logits_tf32, expected)
            finally:
                backend_cuda.allow_tf32 = original_tf32

        try:
            merged = model.merge_and_unload()
            merged.eval()
            with torch.no_grad():
                merged_logits = merged(**inputs).logits
            jt.sync_all()
            merged_array = merged_logits.detach().float().cpu().numpy()
            report["merge_and_unload_vs_same_process"] = {
                "status": "passed",
                **error_metrics(merged_array, expected),
                "max_abs_vs_fresh_unmerged": float(np.max(np.abs(merged_array - logits_a))),
            }
        except Exception as exc:
            report["merge_and_unload_vs_same_process"] = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}

        report["backend_fallback_count"] = int(jt.core.backend_fallback_count())
        validate_framework_identity(identity, expected_core, source_root)
        if report["backend_fallback_count"] != 0:
            raise RuntimeError(f"unexpected backend fallback: {report['backend_fallback_count']}")
        out = Path(os.environ["C29_DIAG_OUTPUT"])
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
