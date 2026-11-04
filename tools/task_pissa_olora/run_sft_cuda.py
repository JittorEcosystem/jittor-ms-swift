"""Run the public ms-swift SFT CLI with exact local-source receipts and strict Jittor CUDA."""
import argparse
from contextlib import ExitStack
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import runpy
import sys
from urllib.parse import unquote, urlparse


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--runtime-report", required=True)
    args, forwarded = parser.parse_known_args()
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "tools" / "training"))
    sys.path.insert(0, str(root / "tools"))
    sys.path.insert(0, str(root / "tools" / "task_pissa_olora"))
    from cupy_runtime import verify_cupy_cuda
    from runtime_identity import framework_identity, import_torch_shim, validate_framework_identity
    from upstream_inventory import verify_installed

    compatibility = json.loads((root / "compatibility.json").read_text())
    expected_core = compatibility["framework_source_commit"]
    core_source = Path(os.environ["C29_CORE_SOURCE_PATH"]).resolve()
    if subprocess.check_output(["git", "-C", str(core_source), "rev-parse", "HEAD"], text=True).strip() != expected_core:
        raise RuntimeError("local 507 source checkout differs from the repository's pinned core commit")
    if subprocess.check_output(["git", "-C", str(core_source), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("pinned local Jittor source tree is modified")

    # Verify the actual non-editable source installs before importing Jittor.
    for name, expected_path in (("jittor", core_source), ("jittor-compat", core_source / "compat")):
        dist = metadata.distribution(name)
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        parsed = urlparse(direct.get("url", ""))
        actual_path = Path(unquote(parsed.path)).resolve() if parsed.scheme == "file" else None
        if actual_path != expected_path.resolve():
            raise RuntimeError(f"{name} is not installed from the pinned source tree: {direct}")

    torch, jt = import_torch_shim()
    import jittor.compat as compat

    identity = framework_identity(jt, compat, expected_core, core_source)
    cupy_probe = verify_cupy_cuda()
    swift_root = Path(__import__("swift").__file__).resolve().parent
    swift_payload = verify_installed(swift_root)
    fallback_before = int(jt.core.backend_fallback_count())
    downstream_dist = metadata.distribution("jittor-ms-swift")
    downstream_direct = json.loads(downstream_dist.read_text("direct_url.json") or "{}")
    downstream_path = Path(unquote(urlparse(downstream_direct.get("url", "")).path)).resolve()
    downstream_commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if downstream_path != root or subprocess.check_output(["git", "-C", str(downstream_path), "rev-parse", "HEAD"], text=True).strip() != downstream_commit:
        raise RuntimeError("installed downstream package does not resolve to this fixed task checkout")

    source_root = Path(os.environ["C29_SWIFT_SOURCE"]).resolve()
    upstream = {}
    for name in ("pissa", "olora"):
        script = source_root / "examples" / "train" / "tuners" / name / "train.sh"
        if not script.is_file():
            raise RuntimeError(f"missing public {name} entry: {script}")
        import hashlib
        upstream[name] = {"path": str(script), "sha256": hashlib.sha256(script.read_bytes()).hexdigest()}

    with ExitStack() as stack:
        stack.enter_context(jt.runtime.scope(use_cuda=1, backend_fallback="error"))
        probe = torch.ones(2, device="cuda").sum()
        if hasattr(probe, "sync"):
            probe.sync()
        probe_device = probe.location() if isinstance(probe, jt.Var) else None
        if not isinstance(probe, jt.Var) or probe_device != "device" or float(probe.item()) != 2:
            raise RuntimeError("pinned public SFT CLI failed the physical CUDA placement probe")

        import swift.cli.main as swift_main
        if swift_main.use_torchrun():
            raise RuntimeError("CUDA-29 requires the approved single-process public Swift CLI")
        original_run = swift_main.subprocess.run

        def run_public_child(command, *run_args, **run_kwargs):
            if (isinstance(command, (list, tuple)) and len(command) >= 2
                    and str(command[1]).endswith("/swift/cli/sft.py")):
                previous_argv = sys.argv
                sys.argv = [str(command[1]), *map(str, command[2:])]
                try:
                    try:
                        runpy.run_path(str(command[1]), run_name="__main__")
                        return subprocess.CompletedProcess(command, 0)
                    except SystemExit as error:
                        return subprocess.CompletedProcess(command, error.code or 0)
                finally:
                    sys.argv = previous_argv
            return original_run(command, *run_args, **run_kwargs)

        swift_main.subprocess.run = run_public_child
        try:
            sys.argv = ["swift", "sft", *forwarded]
            swift_main.cli_main()
        finally:
            swift_main.subprocess.run = original_run
        jt.sync_all()

    fallback_after = int(jt.core.backend_fallback_count())
    if fallback_after != fallback_before:
        raise RuntimeError(f"backend fallback count changed: {fallback_before} -> {fallback_after}")
    validate_framework_identity(identity, expected_core, core_source)
    if verify_installed(swift_root) != swift_payload:
        raise RuntimeError("installed Swift payload changed during CLI execution")
    report = {
        "command": "swift sft",
        "public_arguments": forwarded,
        "downstream_commit": downstream_commit,
        "downstream_install_url": downstream_direct,
        "swift_commit": compatibility["upstream_commit"],
        "swift_version": metadata.version("ms-swift"),
        "swift_source_hashes": upstream,
        "core_commit": expected_core,
        "core_source_path": str(core_source),
        "framework_identity": identity,
        "swift_installed_payload_sha256": swift_payload,
        "cupy_cuda_probe": cupy_probe,
        "gpu": torch.cuda.get_device_name(),
        "probe_device": probe_device,
        "fallback_before": fallback_before,
        "fallback_after": fallback_after,
        "status": "passed",
    }
    Path(args.runtime_report).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
