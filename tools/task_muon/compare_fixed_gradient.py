#!/usr/bin/env python3
"""Run native and candidate one-step references in isolated child processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("muon", "muonclip"), required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    results = {}
    for runtime in ("native", "candidate"):
        env = os.environ.copy()
        env["CUDA30_RUNTIME"] = runtime
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
        env.setdefault("HF_DATASETS_OFFLINE", "1")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        executable = sys.executable
        if runtime == "candidate":
            env["JITTOR_TORCH_SHIM"] = "1"
            env["backend_fallback"] = "error"
            env["use_cuda"] = "1"
        else:
            executable = os.environ.get("CUDA30_NATIVE_PYTHON", sys.executable)
            env.pop("JITTOR_TORCH_SHIM", None)
            env.pop("JITTOR_TORCH_INDEPENDENT", None)
            # The compatibility wheel ships a top-level ``torch`` package.
            # Leaving its overlay on PYTHONPATH would import that package and
            # silently turn the native oracle into the candidate runtime.
            swift_source = os.environ.get("CUDA30_SWIFT_SOURCE")
            if swift_source:
                env["PYTHONPATH"] = str(Path(swift_source).resolve())
            else:
                env.pop("PYTHONPATH", None)
        result_path = out / (runtime + ".json")
        command = [executable, str(here / "optimizer_reference.py"),
                   "--algorithm", args.algorithm, "--mode", runtime,
                   "--output", str(result_path)]
        completed = subprocess.run(command, env=env, text=True, capture_output=True)
        (out / (runtime + ".log")).write_text(completed.stdout + completed.stderr)
        if completed.returncode:
            raise SystemExit("{} reference failed with exit {}: {}".format(
                runtime, completed.returncode, (completed.stdout + completed.stderr)[-5000:]))
        results[runtime] = json.loads(result_path.read_text())
    if results["native"]["algorithm"] != results["candidate"]["algorithm"]:
        raise AssertionError("Native/candidate algorithm identity mismatch")
    if args.algorithm == "muonclip":
        if not results["native"].get("dedicated_clip_branch_effect_verified"):
            raise AssertionError("Native MuonClip clip branch was not verified")
        if not results["candidate"].get("dedicated_clip_branch_effect_verified"):
            raise AssertionError("Candidate MuonClip clip branch was not verified")
        pairs = [(results[r]["qk_parameter"], results["native"]["qk_parameter"])
                 for r in ("candidate",)]
        pairs += [(results["candidate"]["non_qk_parameter"], results["native"]["non_qk_parameter"])]
    else:
        pairs = [(results["candidate"]["muon_matrix"], results["native"]["muon_matrix"]),
                 (results["candidate"]["backup_vector"], results["native"]["backup_vector"])]
    def flatten(value):
        if isinstance(value, list):
            return [x for part in value for x in flatten(part)]
        return [float(value)]
    max_error = max(abs(a - b) for left, right in pairs
                    for a, b in zip(flatten(left), flatten(right)))
    tolerance = 2e-3
    if max_error > tolerance:
        raise AssertionError("native/candidate fixed-gradient update mismatch: {} > {}".format(max_error, tolerance))
    report = {"algorithm": args.algorithm, "native": results["native"],
              "candidate": results["candidate"], "max_abs_update_error": max_error,
              "tolerance": tolerance, "status": "passed"}
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
