"""Instrumentation-only launcher for the CUDA-32 fresh-process inference audit."""

import hashlib
import importlib.metadata as metadata
import json
import os
import sys
from pathlib import Path


def distribution_record(name):
    dist = metadata.distribution(name)
    checked = 0
    mismatches = []
    missing = []
    for entry in dist.files or ():
        expected = entry.hash
        if expected is None:
            continue
        path = Path(dist.locate_file(entry))
        if not path.is_file():
            missing.append(str(entry))
            continue
        digest = hashlib.new(expected.mode, path.read_bytes()).digest()
        import base64
        actual = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
        checked += 1
        if actual != expected.value:
            mismatches.append(str(entry))
    direct_url = dist.read_text("direct_url.json")
    data = json.loads(direct_url) if direct_url else None
    return {
        "version": dist.version,
        "direct_url": data,
        "record_hashed_files_checked": checked,
        "record_mismatches": mismatches,
        "record_missing_files": missing,
    }


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: cuda32_runtime_wrapper.py SWIFT_ENTRYPOINT [ARGS ...]")
    swift_entrypoint, *swift_args = sys.argv[1:]
    if not swift_args or swift_args[0] != "infer":
        raise SystemExit("the CUDA-32 runtime audit supports only the Swift infer route")
    swift_args = swift_args[1:]
    import jittor as jt

    identities = {
        name: distribution_record(name)
        for name in ("jittor", "jittor-compat", "ms-swift", "lora_ga")
    }
    expected_commits = {
        "jittor": "507742d6c03fcad9a8609d078811dc5c4f7eea00",
        "jittor-compat": "507742d6c03fcad9a8609d078811dc5c4f7eea00",
        "lora_ga": "ac3de62cdb258bbefe4ce8466a278164f21672e0",
    }
    for name, commit in expected_commits.items():
        info = identities[name]["direct_url"]
        assert info and info.get("vcs_info", {}).get("commit_id") == commit, (name, info)
    assert identities["ms-swift"]["version"] == "4.5.2"
    swift_url = identities["ms-swift"]["direct_url"]
    assert swift_url and swift_url.get("url") == (
        "https://codeload.github.com/modelscope/ms-swift/tar.gz/"
        "ff5128777dd3dc5538f1a95fbcc29442c327d7d2"
    ), swift_url
    assert swift_url.get("archive_info", {}).get("hash") == (
        "sha256=a6c8da072ef0982e1024a44ea0cfeed9a1543595b1fad0f767fa73930a499ad2"
    ), swift_url
    for name, evidence in identities.items():
        assert evidence["record_hashed_files_checked"] > 0, (name, evidence)
        assert not evidence["record_mismatches"], (name, evidence)
        assert not evidence["record_missing_files"], (name, evidence)

    runtime = {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "executable": sys.executable,
        "prefix": sys.prefix,
        "swift_entrypoint": swift_entrypoint,
        "distributions": identities,
    }
    model_placement = {}
    from swift.pipelines.infer import infer as infer_module

    original_init = infer_module.SwiftInfer.__init__

    def audited_init(pipeline, *args, **kwargs):
        original_init(pipeline, *args, **kwargs)
        model = pipeline.infer_engine.model
        parameters = list(model.parameters())
        cuda = [parameter for parameter in parameters if parameter.device.type == "cuda"]
        model_placement.update({
            "parameter_count": len(parameters),
            "cuda_parameter_count": len(cuda),
            "devices": sorted({str(parameter.device) for parameter in parameters}),
            "hf_device_map": getattr(model, "hf_device_map", None),
        })

    infer_module.SwiftInfer.__init__ = audited_init
    exit_code = 0
    runtime["fallback_before_inference"] = int(jt.core.backend_fallback_count())
    try:
        infer_module.infer_main(swift_args)
    except SystemExit as error:
        exit_code = error.code if isinstance(error.code, int) else (0 if error.code is None else 1)
    finally:
        runtime["fallback_after_inference"] = int(jt.core.backend_fallback_count())
        runtime["fallback_delta"] = runtime["fallback_after_inference"] - runtime["fallback_before_inference"]
        runtime["model_placement"] = model_placement
        runtime["inference_exit_code"] = exit_code
        print("CUDA32_RUNTIME_AUDIT=" + json.dumps(runtime, sort_keys=True, default=str), flush=True)
    if exit_code:
        raise SystemExit(exit_code)
    assert model_placement.get("parameter_count", 0) > 0, "model parameters were not observed"
    assert model_placement.get("cuda_parameter_count", 0) > 0, "model has no CUDA parameters"
    assert runtime["fallback_delta"] == 0, runtime


if __name__ == "__main__":
    main()
