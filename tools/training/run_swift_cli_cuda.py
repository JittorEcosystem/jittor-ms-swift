"""Run the public ms-swift CLI module under the pinned Jittor CUDA runtime.

This is a task-local launcher: it initializes Jittor before Swift imports the
Torch namespace and keeps the strict no-fallback CUDA scope around the public
``swift sft`` or ``swift infer`` module entrypoint.
"""

import argparse
from contextlib import ExitStack
import importlib.metadata as metadata
import subprocess
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("sft", "infer", "reload-forward"))
    parser.add_argument("--runtime-report", required=True)
    args, forwarded = parser.parse_known_args()

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "tools" / "training"))
    sys.path.insert(0, str(root / "tools"))
    from _ecosystem_runner import _import_torch, _select_device
    from protocol_runtime import (
        _distribution_identity,
        framework_identity,
        validate_framework_identity,
    )
    from upstream_inventory import verify_installed

    compatibility = json.loads((root / "compatibility.json").read_text())
    expected_framework = compatibility["framework_source_commit"]
    # Check VCS identity before importing Jittor: import initializes CUDA and
    # compiles the core, so a wrong shared environment must fail cheaply.
    for distribution_name in ("jittor", "jittor-compat"):
        distribution = metadata.distribution(distribution_name)
        direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
        if direct_url.get("vcs_info", {}).get("commit_id") != expected_framework:
            raise RuntimeError(
                "Expected {} VCS commit {}, got {}".format(
                    distribution_name,
                    expected_framework,
                    direct_url.get("vcs_info", {}).get("commit_id"),
                )
            )
        owned_file = (
            "jittor/__init__.py"
            if distribution_name == "jittor"
            else "jittor/compat/__init__.py"
        )
        receipt = _distribution_identity(
            distribution_name,
            distribution.locate_file(owned_file),
            expected_framework,
            dist=distribution,
        )
        print(
            "PRE_JITTOR_VCS_RECEIPT",
            distribution_name,
            receipt["version"],
            receipt["commit"],
            receipt["record_sha256"],
            len(receipt["files_sha256"]),
        )

    torch = _import_torch("jittor")
    import jittor as jt

    identity = framework_identity()
    validate_framework_identity(identity, expected_framework)
    swift_root = Path(__import__("swift").__file__).resolve().parent
    swift_payload = verify_installed(swift_root)
    fallback_before = int(jt.core.backend_fallback_count())

    with ExitStack() as stack:
        stack.enter_context(jt.runtime.scope(use_cuda=1, backend_fallback="error"))
        probe = torch.ones(2, device="cuda").sum()
        if hasattr(probe, "sync"):
            probe.sync()
        probe_device = probe.location() if isinstance(probe, jt.Var) else None
        if not isinstance(probe, jt.Var) or probe_device != "device" or float(probe.item()) != 2:
            raise RuntimeError("Formal candidate failed its physical CUDA placement probe")

        if args.command == "reload-forward":
            reload_parser = argparse.ArgumentParser()
            reload_parser.add_argument("--model", required=True)
            reload_parser.add_argument("--adapter", required=True)
            reload_parser.add_argument("--token-file", required=True)
            reload_parser.add_argument("--output", required=True)
            reload_args = reload_parser.parse_args(forwarded)
            tokens = Path(reload_args.token_file).read_text().split()
            from peft import PeftModel
            from swift.model import get_model_processor

            base_model, processor = get_model_processor(
                reload_args.model,
                load_model=True,
                download_model=False,
                new_special_tokens=tokens,
                task_type="causal_lm",
                torch_dtype=torch.float32,
            )
            model = PeftModel.from_pretrained(base_model, reload_args.adapter, is_trainable=False)
            model.eval()
            tokenizer = getattr(processor, "tokenizer", processor)
            token = tokens[-1]
            token_id = tokenizer.convert_tokens_to_ids(token)
            embed_rows = int(model.get_input_embeddings().weight.shape[0])
            if token_id is None or token_id >= embed_rows:
                raise RuntimeError("Reloaded model embedding table does not cover the added token ID")
            encoded = tokenizer("Answer briefly using " + token, return_tensors="pt")
            move = _select_device(torch, "jittor", "cuda", policy_stack=stack)
            encoded = {key: move(value) for key, value in encoded.items()}
            input_ids = encoded["input_ids"].numpy().tolist()[0]
            if token_id not in input_ids:
                raise RuntimeError("Reloaded tokenizer did not encode the added token in the probe input")
            with torch.no_grad():
                output = model(**encoded)
            logits = output.logits
            jt.sync_all()
            finite = torch.isfinite(logits).all()
            if not bool(finite.item()):
                raise RuntimeError("Reloaded model produced non-finite logits")
            max_abs_logit = float(torch.abs(logits).max().item())
            generated_ids = model.generate(**encoded, max_new_tokens=8, do_sample=False)
            jt.sync_all()
            generated = tokenizer.decode(generated_ids[0].numpy().tolist(), skip_special_tokens=False)
            if not generated.strip():
                raise RuntimeError("Reloaded model produced an empty bounded generation")
            Path(reload_args.output).write_text(json.dumps({
                "adapter": reload_args.adapter,
                "token": token,
                "token_id": token_id,
                "tokenizer_length": len(tokenizer),
                "input_embedding_rows": embed_rows,
                "embedding_expanded": embed_rows > token_id,
            "input_contains_added_token_id": token_id in input_ids,
                "logit_shape": list(logits.shape),
                "all_logits_finite": True,
                "max_abs_logit": max_abs_logit,
                "generated_text": generated,
                "generated_token_count": int(generated_ids.shape[-1] - encoded["input_ids"].shape[-1]),
                "status": "passed",
            }, ensure_ascii=False, indent=2) + "\n")
        else:
            if os.environ.get("CUDA26_OBSERVER") == "1":
                from cuda26_observer import install as install_cuda26_observer
                install_cuda26_observer()
            import swift.cli.main as swift_main
            if swift_main.use_torchrun():
                raise RuntimeError("CUDA-23 expects the approved single-process Swift CLI path")

            original_run = swift_main.subprocess.run

            def run_public_child(command, *run_args, **run_kwargs):
                if (isinstance(command, (list, tuple)) and len(command) >= 2
                        and str(command[1]).endswith("/swift/cli/" + args.command + ".py")):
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
                sys.argv = ["swift", args.command, *forwarded]
                swift_main.cli_main()
            finally:
                swift_main.subprocess.run = original_run
        jt.sync_all()

    fallback_after = int(jt.core.backend_fallback_count())
    if fallback_after != fallback_before:
        raise RuntimeError("Jittor fallback counter changed during public Swift execution")
    if verify_installed(swift_root) != swift_payload:
        raise RuntimeError("Installed Swift source changed during execution")

    report = {
        "command": args.command,
        "public_arguments": forwarded,
        "downstream_commit": subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "swift_upstream_commit": compatibility["upstream_commit"],
        "framework_source_commit": expected_framework,
        "official_train_script_git_blob_sha1": "61fb76291786c7f9ec5588dd90e389b64a92ea5c",
        "integration_version": metadata.version("jittor-ms-swift"),
        "swift_version": metadata.version("ms-swift"),
        "framework_identity": identity,
        "swift_source_sha256": swift_payload,
        "hardware": torch.cuda.get_device_name(),
        "probe_device": probe_device,
        "fallback_before": fallback_before,
        "fallback_after": fallback_after,
        "status": "passed",
    }
    Path(args.runtime_report).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
