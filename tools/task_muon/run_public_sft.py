#!/usr/bin/env python3
"""Run one public `swift sft` optimizer case with task-local identity/clip tracing."""
import argparse
from contextlib import ExitStack
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--runtime-report", required=True)
    forwarded, unknown = parser.parse_known_args()
    cli_args = unknown[1:] if unknown and unknown[0] == "--" else unknown
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "tools" / "training"))
    sys.path.insert(0, str(root / "tools"))
    from protocol_runtime import _distribution_identity, validate_framework_identity
    from upstream_inventory import verify_installed

    compatibility = json.loads((root / "compatibility.json").read_text())
    expected = compatibility["framework_source_commit"]
    repo_head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    integration = metadata.distribution("jittor-ms-swift")
    integration_direct = json.loads(integration.read_text("direct_url.json") or "{}")
    integration_commit = integration_direct.get("vcs_info", {}).get("commit_id")
    if integration_commit != repo_head:
        raise RuntimeError("Installed jittor-ms-swift VCS commit {} does not match checkout {}".format(
            integration_commit, repo_head))
    expected_vcs = {"jittor", "jittor-compat"}
    dists = {}
    for name in sorted(expected_vcs):
        dist = metadata.distribution(name)
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        commit = direct.get("vcs_info", {}).get("commit_id")
        if commit != expected:
            raise RuntimeError("Expected {} VCS commit {}, got {}".format(name, expected, commit))
        dists[name] = dist

    os.environ["JITTOR_TORCH_SHIM"] = "1"
    import jittor as jt
    import jittor.compat as compat
    import torch

    identity = {
        "jittor": _distribution_identity("jittor", jt.__file__, expected, dist=dists["jittor"]),
        "jittor-compat": _distribution_identity("jittor-compat", compat.__file__, expected, dist=dists["jittor-compat"]),
    }
    validate_framework_identity(identity, expected)
    swift_root = Path(__import__("swift").__file__).resolve().parent
    swift_payload = verify_installed(swift_root)
    fallback_before = int(jt.core.backend_fallback_count())

    trace_path = root / "upstream" / "snapshot" / "source" / "swift" / "optimizers" / "muonclip.py"
    trace_body_line = next(i + 1 for i, line in enumerate(trace_path.read_text().splitlines())
                           if "gamma = qk_clip_tau / float(max_logits)" in line)
    counts = {"optimizer_step_calls": 0, "qk_clip_branch_hits": 0, "clip_samples": []}
    trace_target = "muonclip.py" if "muonclip" in " ".join(cli_args).lower() else "toy_train.py"
    loguru_injected = False
    if trace_target == "toy_train.py":
        from test_only_import_shims import install_moonlight_logger_if_missing
        loguru_injected = install_moonlight_logger_if_missing()

    def global_trace(frame, event, arg):
        code = frame.f_code
        if Path(code.co_filename).name != trace_target or code.co_name != "step":
            return None
        if event == "call":
            counts["optimizer_step_calls"] += 1
        if trace_target != "muonclip.py":
            return None
        def local_trace(frame, event, arg):
            if (trace_target == "muonclip.py" and event == "line"
                    and frame.f_lineno == trace_body_line):
                local = frame.f_locals
                if local.get("is_qk_group") and local.get("max_logits") is not None:
                    counts["qk_clip_branch_hits"] += 1
                    if len(counts["clip_samples"]) < 64:
                        counts["clip_samples"].append({
                            "max_logits": float(local["max_logits"]),
                            "qk_clip_tau": float(local["qk_clip_tau"]),
                            "parameter_shape": list(local["p"].shape),
                        })
            return local_trace
        return local_trace

    output_dir = Path(os.environ["CUDA30_OUTPUT_DIR"]).resolve()
    before = set(output_dir.rglob("*.safetensors")) if output_dir.exists() else set()
    with ExitStack() as stack:
        stack.enter_context(jt.runtime.scope(use_cuda=1, backend_fallback="error"))
        probe = torch.ones(2, device="cuda").sum()
        if hasattr(probe, "sync"):
            probe.sync()
        probe_location = probe.location() if isinstance(probe, jt.Var) else None
        probe_value = float(probe.item()) if isinstance(probe, jt.Var) else None
        if not isinstance(probe, jt.Var) or probe_location != "device" or probe_value != 2:
            raise RuntimeError("Candidate failed the physical CUDA placement probe: "
                               "type={}, location={}, value={}".format(
                                   type(probe).__name__, probe_location, probe_value))
        import swift.cli.main as swift_main
        if swift_main.use_torchrun():
            raise RuntimeError("CUDA-30 requires the approved single-process Swift CLI path")
        # The pinned public Muon callback reads local_repo_path from its
        # training-arguments object, although Swift carries that field on
        # ModelArguments. Supply the already approved task-local checkout in
        # this test process so the callback cannot attempt a network clone.
        from swift.optimizers.muon import MuonOptimizerCallback
        original_muon_create_optimizer = MuonOptimizerCallback.create_optimizer
        def create_muon_optimizer_with_local_repo(self, model=None):
            if not getattr(self.args, "local_repo_path", None):
                self.args.local_repo_path = str(Path(
                    os.environ["CUDA30_MOONLIGHT_EXAMPLES"]).resolve().parent)
            return original_muon_create_optimizer(self, model)
        MuonOptimizerCallback.create_optimizer = create_muon_optimizer_with_local_repo
        original_run = swift_main.subprocess.run
        def run_public_child(command, *args, **kwargs):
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
            return original_run(command, *args, **kwargs)
        swift_main.subprocess.run = run_public_child
        sys.settrace(global_trace)
        try:
            sys.argv = ["swift", "sft", *cli_args]
            swift_main.cli_main()
        finally:
            sys.settrace(None)
            swift_main.subprocess.run = original_run
            MuonOptimizerCallback.create_optimizer = original_muon_create_optimizer
        jt.sync_all()
    fallback_after = int(jt.core.backend_fallback_count())
    if fallback_after != fallback_before:
        raise RuntimeError("Jittor fallback counter changed during public Swift SFT")
    if counts["optimizer_step_calls"] != 3:
        raise RuntimeError("Expected 3 optimizer step calls, got {}".format(counts["optimizer_step_calls"]))
    if trace_target == "muonclip.py" and counts["qk_clip_branch_hits"] <= 0:
        raise RuntimeError("MuonClip dedicated QK clipping branch was not triggered in public SFT")
    trainer_state = output_dir / "trainer_state.json"
    if not trainer_state.is_file():
        matches = list(output_dir.rglob("trainer_state.json"))
        if not matches:
            raise RuntimeError("Missing Trainer state after public SFT")
        trainer_state = matches[-1]
    state = json.loads(trainer_state.read_text())
    if int(state.get("global_step", -1)) != 3:
        raise RuntimeError("Trainer state does not confirm exactly three SFT updates")
    after = sorted(str(p) for p in output_dir.rglob("*.safetensors"))
    if not after:
        raise RuntimeError("Full SFT did not save a SafeTensors checkpoint")
    if not any(Path(p) not in before for p in after):
        raise RuntimeError("Full SFT checkpoint was not created during this run")
    if verify_installed(swift_root) != swift_payload:
        raise RuntimeError("Installed Swift source changed during execution")
    report = {
        "status": "passed", "optimizer": trace_target,
        "test_only_noop_loguru_injected": loguru_injected,
        "public_arguments": cli_args, "optimizer_step_calls": counts["optimizer_step_calls"],
        "qk_clip_branch_hits": counts["qk_clip_branch_hits"], "clip_samples": counts["clip_samples"],
        "global_step": int(state["global_step"]), "training_log_entries": len(state.get("log_history", [])),
        "checkpoint_files": after, "fallback_before": fallback_before,
        "fallback_after": fallback_after, "framework_identity": identity,
        "swift_version": metadata.version("ms-swift"),
        "integration_version": integration.version,
        "integration_direct_url": integration_direct,
        "swift_source_sha256": swift_payload, "hardware": torch.cuda.get_device_name(),
        "downstream_commit": repo_head,
    }
    Path(forwarded.runtime_report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
