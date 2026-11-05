#!/usr/bin/env python3
"""Run the pinned public Swift SFT CLI with streaming and record consumed rows."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys
import subprocess
from datetime import datetime, timezone


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(value) -> str:
    import numpy as np
    import torch
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    array = np.ascontiguousarray(value.detach().float().cpu().numpy())
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def verify_downstream_install() -> dict:
    checkout = Path(os.environ["CUDA22_DOWNSTREAM_CHECKOUT"]).resolve()
    receipt_path = Path(os.environ["CUDA22_BUILD_RECEIPT"]).resolve()
    if not checkout.is_dir() or not receipt_path.is_file():
        raise RuntimeError("CUDA-22 new-repository checkout or build receipt is missing")
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"], text=True).strip()
    build_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if dirty or commit != build_receipt.get("downstream_commit"):
        raise RuntimeError("Downstream checkout differs from the clean commit installed in the task venv")
    import jittor_ms_swift
    installed_module = Path(jittor_ms_swift.__file__).resolve()
    dist = importlib.metadata.distribution("jittor-ms-swift")
    prefix = Path(sys.prefix).resolve()
    if prefix not in installed_module.parents or prefix not in Path(dist._path).resolve().parents:
        raise RuntimeError("jittor-ms-swift did not resolve from the isolated CUDA-22 environment")
    check_versions = getattr(jittor_ms_swift, "check_versions", None)
    if check_versions is None:
        raise RuntimeError("Installed downstream package lacks check_versions")
    versions = check_versions()
    record = Path(dist._path) / "RECORD"
    if not record.is_file():
        raise RuntimeError("Installed downstream package has no pip-generated RECORD")
    return {
        "repository": "https://github.com/JittorEcosystem/jittor-ms-swift.git",
        "downstream_commit": commit,
        "downstream_version": dist.version,
        "downstream_module": str(installed_module),
        "distribution_metadata": str(Path(dist._path).resolve()),
        "record_sha256": sha256_file(record),
        "direct_url": json.loads(dist.read_text("direct_url.json") or "{}"),
        "build_receipt": build_receipt,
        "dependency_versions": versions,
    }


def runtime_preflight(receipt_path: Path) -> None:
    os.environ["JITTOR_TORCH_SHIM"] = "1"
    import jittor as jt
    from jittor._runtime.fallback import forbid_backend_fallbacks
    import torch
    if not hasattr(torch, "_torch_compat_install_context"):
        raise RuntimeError("Candidate marker missing in isolated downstream environment")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the Slurm allocation")
    downstream = verify_downstream_install()
    checkout = Path(os.environ["CUDA22_DOWNSTREAM_CHECKOUT"]).resolve()
    sys.path.insert(0, str(checkout / "tools" / "training"))
    from protocol_runtime import framework_identity, validate_framework_identity
    frameworks = framework_identity()
    validate_framework_identity(frameworks, os.environ["CUDA22_EXPECTED_CORE_COMMIT"])
    with jt.runtime.scope(use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
        before = int(jt.core.backend_fallback_count())
        value = torch.tensor([1.0, 2.0], device="cuda")
        result = float((value * value).sum().item())
        after = int(jt.core.backend_fallback_count())
    if result != 5.0 or after != before:
        raise AssertionError(f"CUDA compat smoke failed: result={result}, fallback={before}->{after}")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps({
        "task_id": "CUDA-22",
        "phase": "slurm-environment-preflight",
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "node": os.environ.get("SLURMD_NODENAME"),
        "gpu": torch.cuda.get_device_name(),
        "framework_receipts": frameworks,
        "downstream_install": downstream,
        "cuda_result": result,
        "fallback_count_before": before,
        "fallback_count_after": after,
        "status": "pass",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("CUDA22_ENVIRONMENT_PREFLIGHT_PASS", json.dumps({
        "job_id": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"),
        "gpu": torch.cuda.get_device_name(), "cuda_result": result,
        "downstream_commit": downstream["downstream_commit"], "fallback_delta": after - before,
    }), flush=True)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--preflight":
        runtime_preflight(Path(sys.argv[2]).resolve())
        return
    if len(sys.argv) != 4:
        raise SystemExit("usage: streaming_probe.py MODEL DATASET OUTPUT")
    model, dataset, output = map(Path, sys.argv[1:])
    model, dataset, output = model.resolve(), dataset.resolve(), output.resolve()
    if not model.is_dir() or not dataset.is_file() or output.exists():
        raise RuntimeError("Require existing model/data and a fresh output directory")
    step_count = int(os.environ.get("CUDA22_STREAMING_MAX_STEPS", "3"))
    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    questions = [row["messages"][0]["content"] for row in rows]
    answers = [row["messages"][-1]["content"] for row in rows]
    if step_count < 1 or len(rows) < step_count or not all(q and a for q, a in zip(questions, answers)):
        raise RuntimeError("Fixed JSONL must contain at least three user/assistant message rows")
    output.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MODELSCOPE_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      WANDB_DISABLED="true", PYTHONDONTWRITEBYTECODE="1")

    os.environ["JITTOR_TORCH_SHIM"] = "1"
    started_at = datetime.now(timezone.utc).isoformat()
    import jittor as jt
    from jittor._runtime.fallback import forbid_backend_fallbacks
    import torch
    if not hasattr(torch, "_torch_compat_install_context"):
        raise RuntimeError("Candidate marker missing: native Torch would invalidate this run")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable inside the Slurm allocation")
    with jt.runtime.scope(use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
        fallback_before = int(jt.core.backend_fallback_count())
        task_source = Path(os.environ["CUDA22_DOWNSTREAM_CHECKOUT"]).resolve()
        formal_tools = task_source / "tools/training"
        if not formal_tools.is_dir():
            raise RuntimeError("CUDA-22 downstream source checkout is missing")
        sys.path.insert(0, str(formal_tools))
        from protocol_runtime import framework_identity, validate_framework_identity
        framework_receipts = framework_identity()
        expected_core = os.environ["CUDA22_EXPECTED_CORE_COMMIT"]
        validate_framework_identity(framework_receipts, expected_core)
        downstream = verify_downstream_install()
        from transformers import TrainerCallback
        from swift.pipelines.train.sft import SwiftSft

        observations: list[dict] = []
        per_step_before: dict[int, dict[str, str]] = {}
        trainable_names: list[str] = []
        original_train = SwiftSft.train

        class UpdateAudit(TrainerCallback):
            def __init__(self, trainer):
                self.trainer = trainer

            def on_train_begin(self, args, state, control, model=None, **kwargs):
                active_model = model if model is not None else self.trainer.model
                for name, param in active_model.named_parameters():
                    if param.requires_grad:
                        trainable_names.append(name)
                if not trainable_names:
                    raise AssertionError("SFT has no trainable parameters")

            def on_step_begin(self, args, state, control, **kwargs):
                step = int(state.global_step) + 1
                per_step_before[step] = {
                    name: tensor_hash(param)
                    for name, param in self.trainer.model.named_parameters()
                    if param.requires_grad
                }

            def on_step_end(self, args, state, control, **kwargs):
                step = int(state.global_step)
                before = per_step_before.pop(step, None)
                if before is None:
                    raise AssertionError(f"Missing parameter snapshot before step {step}")
                after = {
                    name: tensor_hash(param)
                    for name, param in self.trainer.model.named_parameters()
                    if param.requires_grad
                }
                changed = sorted(name for name in before if before[name] != after[name])
                if not changed:
                    raise AssertionError(f"No trainable parameter changed at optimizer step {step}")
                record = next((item for item in observations if item["step"] == step), None)
                if record is None:
                    raise AssertionError(f"No consumed batch recorded for step {step}")
                record["changed_parameter_count"] = len(changed)
                record["changed_parameter_names"] = changed
                record["trainable_parameter_sha256"] = after
                print(f"CUDA22_UPDATE_DONE step={step} changed_parameters={len(changed)}", flush=True)

        trainer_ref = {}

        def observed_train(self, trainer):
            trainer_ref["trainer"] = trainer
            trainer.add_callback(UpdateAudit(trainer))
            original_compute_loss = trainer.compute_loss

            def recorded_loss(model, inputs, *args, **kwargs):
                step = int(trainer.state.global_step) + 1
                if step > step_count:
                    return original_compute_loss(model, inputs, *args, **kwargs)
                input_ids = inputs.get("input_ids")
                labels = inputs.get("labels")
                if input_ids is None or labels is None:
                    raise AssertionError("Consumed SFT batch lacks input_ids or labels")
                tokenizer = getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None)
                if tokenizer is None:
                    raise AssertionError("Cannot decode consumed batch without the training tokenizer")
                input_values = input_ids[0].detach().cpu().tolist()
                label_values = labels[0].detach().cpu().tolist()
                label_tokens = [token for token in label_values if token >= 0]
                input_text = tokenizer.decode(input_values, skip_special_tokens=False)
                label_text = tokenizer.decode(label_tokens, skip_special_tokens=False)
                expected_index = step - 1
                if questions[expected_index] not in input_text:
                    raise AssertionError(
                        f"Streaming order mismatch at step {step}: expected question {questions[expected_index]!r}; "
                        f"decoded input was {input_text!r}")
                if answers[expected_index] not in label_text:
                    raise AssertionError(
                        f"Label mismatch at step {step}: expected response {answers[expected_index]!r}; "
                        f"decoded labels were {label_text!r}")
                result = original_compute_loss(model, inputs, *args, **kwargs)
                loss = result[0] if isinstance(result, tuple) else result
                loss_value = float(loss.detach().float().cpu().item())
                if not (loss_value == loss_value and abs(loss_value) != float("inf")):
                    raise AssertionError(f"Non-finite loss at step {step}: {loss_value}")
                observations.append({
                    "step": step,
                    "source_row_index": expected_index,
                    "question": questions[expected_index],
                    "expected_response": answers[expected_index],
                    "input_ids": input_values,
                    "labels": label_values,
                    "decoded_input": input_text,
                    "decoded_labels": label_text,
                    "loss": loss_value,
                })
                return result

            trainer.compute_loss = recorded_loss
            return original_train(self, trainer)

        SwiftSft.train = observed_train
        sys.argv = [
            "swift.cli.sft", "--model", str(model), "--model_type", "qwen2",
            "--torch_dtype", "float32", "--fp16", "false", "--bf16", "false",
            "--attn_impl", "eager", "--tuner_type", "lora", "--lora_rank", "8",
            "--lora_alpha", "32", "--lora_dropout", "0", "--dataset", str(dataset),
            "--streaming", "true", "--max_steps", str(step_count), "--dataset_shuffle", "false",
            "--train_dataloader_shuffle", "false", "--output_dir", str(output / "swift-output"),
            "--add_version", "false", "--max_length", "64", "--per_device_train_batch_size", "1",
            "--gradient_accumulation_steps", "1", "--learning_rate", "0.0001",
            "--lr_scheduler_type", "constant", "--optim", "adamw_torch", "--weight_decay", "0",
            "--gradient_checkpointing", "false", "--dataloader_num_workers", "0",
            "--report_to", "none", "--save_strategy", "no", "--logging_steps", "1",
            "--eval_strategy", "no", "--seed", "2026", "--data_seed", "2026",
            "--check_model", "false", "--use_logits_to_keep", "false",
        ]
        # Exercise the public entry point with datasets' unmodified shared
        # epoch implementation; the Jittor compat Tensor now owns real shared
        # CPU int64 storage.
        runpy.run_module("swift.cli.sft", run_name="__main__")

        if len(observations) != step_count or [item["step"] for item in observations] != list(range(1, step_count + 1)):
            raise AssertionError(f"Expected exactly {step_count} ordered streaming updates; got {len(observations)}")
        fallback_after = int(jt.core.backend_fallback_count())
        if fallback_after != fallback_before:
            raise AssertionError(f"Backend fallback count changed: {fallback_before} -> {fallback_after}")
        receipt = {
            "task_id": "CUDA-22",
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "runtime": "jittor_torch_compat_cuda",
            "source": {
                "ms_swift_version": importlib.metadata.version("ms-swift"),
                "downstream_install": downstream,
                "framework_receipts": framework_receipts,
                "dataset_sha256": sha256_file(dataset),
                "dataset_path": str(dataset),
                "model_path": str(model),
                "model_weights_sha256": sha256_file(model / "model.safetensors"),
                "core_commit": expected_core,
                "upstream_swift_commit": "ff5128777dd3dc5538f1a95fbcc29442c327d7d2",
                "datasets_version": importlib.metadata.version("datasets"),
            },
            "config": {
                "entrypoint": "swift sft",
                "streaming": True,
                "max_steps": step_count,
                "dataset_shuffle": False,
                "train_dataloader_shuffle": False,
                "precision": "float32",
                "tuner": "LoRA rank=8 alpha=32 dropout=0",
                "batch_size": 1,
                "dataloader_num_workers": 0,
                "dataset_epoch_storage": "native Jittor compat shared CPU int64 tensor; no datasets monkeypatch",
                "gradient_accumulation_steps": 1,
                "max_length": 64,
                "optimizer": "adamw_torch",
                "learning_rate": 1e-4,
                "seed": 2026,
            },
            "steps": observations,
            "trainable_parameter_count": len(trainable_names),
            "fallback_count_before": fallback_before,
            "fallback_count_after": fallback_after,
            "result": "pass",
        }
        (output / "streaming-receipt.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("CUDA22_STREAMING_PASS", json.dumps({
            "steps": len(observations), "losses": [item["loss"] for item in observations],
            "changed_parameters": [item["changed_parameter_count"] for item in observations],
            "fallback_delta": fallback_after - fallback_before,
        }), flush=True)


if __name__ == "__main__":
    main()
