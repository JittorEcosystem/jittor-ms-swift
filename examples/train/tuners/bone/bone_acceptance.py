"""Run the public Swift BoNE SFT path and audit its saved adapter.

Both actions must run in a Slurm CUDA allocation with the fixed project runtime.
The training action uses Swift's registered ``tuner_type='bone'`` through its
normal SFT pipeline. The reload action is a separate process which loads the
saved adapter through Swift's public API and checks every saved trainable tensor.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest_tensor(value):
    import numpy as np

    array = np.ascontiguousarray(value.detach().cpu().numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def require_cuda(torch):
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURMD_NODENAME"):
        raise RuntimeError("BoNE acceptance must run on an allocated Slurm compute node")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this allocation")


def training(args, torch, jt, fallback_before):
    import importlib.metadata as metadata
    import swift
    from swift.arguments import SftArguments
    from swift.pipelines.train.sft import SwiftSft
    from swift.trainers import TrainerFactory
    from transformers import TrainerCallback

    parameters = {}
    initial_hashes = {}
    allowed_names = []
    gradient_norms = []
    step_hashes = []

    class Audit(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer
            self.parameters = dict(trainer.model.named_parameters())
            for name, parameter in self.parameters.items():
                if parameter.device.type != "cuda":
                    raise AssertionError("Model parameter is not on CUDA: " + name)
            self.trainable = {name: value for name, value in self.parameters.items()
                              if value.requires_grad}
            if not self.trainable:
                raise AssertionError("BoNE created no trainable tensors")
            if not all("bone_block" in name for name in self.trainable):
                raise AssertionError("A non-BoNE tensor is trainable: " + repr(sorted(self.trainable)))
            if not all(parameter.dtype == torch.float32 for parameter in self.parameters.values()):
                raise AssertionError("All model parameters must use FP32")
            for name, value in self.parameters.items():
                initial_hashes[name] = digest_tensor(value)
            allowed_names.extend(sorted(self.trainable))

        def on_pre_optimizer_step(self, training_args, state, control, **kwargs):
            norms = {}
            for name, parameter in self.trainable.items():
                grad = parameter.grad
                if grad is None:
                    raise AssertionError("Missing BoNE gradient: " + name)
                if not bool(torch.isfinite(grad).all().item()):
                    raise AssertionError("Non-finite BoNE gradient: " + name)
                maximum = float(grad.detach().abs().max().cpu().item())
                if maximum <= 0:
                    raise AssertionError("Zero BoNE gradient: " + name)
                norms[name] = maximum
            gradient_norms.append({"step": int(state.global_step) + 1, "l2": norms})

        def on_step_end(self, training_args, state, control, **kwargs):
            step_hashes.append({
                name: digest_tensor(value)
                for name, value in self.trainable.items()
            })

    class ObservedSft(SwiftSft):
        def train(self, trainer):
            if type(trainer) is not TrainerFactory.get_trainer_cls(self.args):
                raise AssertionError("Swift selected an unexpected Trainer implementation")
            audit = Audit(trainer)
            trainer.add_callback(audit)
            result = super().train(trainer)
            if int(trainer.state.global_step) != 3:
                raise AssertionError("Expected exactly three optimizer updates")
            return result

    args.output.mkdir(parents=True, exist_ok=False)
    sft_args = SftArguments(
        model=str(args.model), model_type="qwen2", template="qwen",
        dataset=[str(args.dataset)], split_dataset_ratio=0.0,
        output_dir=str(args.output / "trainer"), add_version=False,
        tuner_type="bone", target_modules=["q_proj", "v_proj"],
        reft_rank=2, init_weights=True,
        torch_dtype="float32", use_cpu=False, bf16=False, fp16=False,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        max_steps=3, max_length=128, learning_rate=0.001, weight_decay=0.0,
        optim="adamw_torch", lr_scheduler_type="constant", warmup_steps=0,
        max_grad_norm=0.0, gradient_checkpointing=False,
        dataset_shuffle=False, train_dataloader_shuffle=False,
        dataloader_num_workers=0, dataloader_pin_memory=False,
        dataset_num_proc=1, logging_steps=1, disable_tqdm=True, report_to=[],
        save_strategy="steps", save_steps=3, save_total_limit=1,
        save_only_model=False, eval_strategy="no", check_model=False,
        use_logits_to_keep=False, tf32=False, seed=31, data_seed=31,
    )

    class CaptureSft(ObservedSft):
        def train(self, trainer):
            result = super().train(trainer)
            parameters.update(dict(trainer.model.named_parameters()))
            return result

    CaptureSft(sft_args).main()
    final_hashes = {name: digest_tensor(value) for name, value in parameters.items()}
    changed_bone = [name for name in allowed_names if final_hashes[name] != initial_hashes[name]]
    if changed_bone != allowed_names:
        raise AssertionError("One or more permitted BoNE tensors did not update")
    changed_frozen = [name for name in initial_hashes
                      if name not in allowed_names and final_hashes[name] != initial_hashes[name]]
    if changed_frozen:
        raise AssertionError("Frozen tensors changed: " + repr(changed_frozen[:10]))
    if len(gradient_norms) != 3 or len(step_hashes) != 3:
        raise AssertionError("Gradient/update audit did not observe exactly three steps")
    previous = {name: initial_hashes[name] for name in allowed_names}
    for index, snapshot in enumerate(step_hashes, 1):
        unchanged = [name for name in allowed_names if snapshot[name] == previous[name]]
        if unchanged:
            raise AssertionError(f"BoNE tensors did not update at optimizer step {index}: {unchanged[:10]}")
        previous = snapshot
    if any(final_hashes[name] != step_hashes[-1][name] for name in allowed_names):
        raise AssertionError("Final saved parameters differ from the third-step observation")

    adapter = args.output / "trainer" / "checkpoint-3"
    if not (adapter / "adapter_config.json").is_file():
        raise AssertionError("Swift did not save the public PEFT adapter config")
    weight_candidates = [adapter / "adapter_model.safetensors", adapter / "adapter_model.bin"]
    if not any(path.is_file() for path in weight_candidates):
        raise AssertionError("Swift did not save adapter weights")
    report = {
        "task": "CUDA-31",
        "phase": "train",
        "repository_commit": subprocess.check_output(
            ["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
        "swift_sft": "swift.pipelines.train.sft.SwiftSft.main",
        "tuner_type": "bone",
        "peft_config": "BoneConfig",
        "model": str(args.model),
        "dataset": str(args.dataset),
        "steps": 3,
        "dtype": "float32",
        "target_modules": ["q_proj", "v_proj"],
        "rank": 2,
        "device": torch.cuda.get_device_name(),
        "job_id": os.environ["SLURM_JOB_ID"],
        "node": os.environ["SLURMD_NODENAME"],
        "pid": os.getpid(),
        "trainable_names": sorted(allowed_names),
        "trainable_count": len(allowed_names),
        "changed_trainable_names": changed_bone,
        "changed_frozen_names": changed_frozen,
        "gradient_l2_by_step": gradient_norms,
        "per_step_parameter_sha256": step_hashes,
        "initial_sha256": initial_hashes,
        "final_sha256": final_hashes,
        "saved_adapter": str(adapter),
        "saved_adapter_files": sorted(path.name for path in adapter.iterdir() if path.is_file()),
        "framework_fallback_count_before": int(fallback_before),
        "framework_fallback_count_after": int(jt.core.backend_fallback_count()),
        "runtime_identity": {
            "swift_version": metadata.version("ms-swift"),
            "swift_module": str(Path(swift.__file__).resolve()),
            "jittor_version": metadata.version("jittor"),
            "torch_version": metadata.version("torch"),
            "peft_version": metadata.version("peft"),
        },
    }
    if report["framework_fallback_count_before"] != report["framework_fallback_count_after"]:
        raise AssertionError("Jittor backend fallback occurred")
    write_json(args.report, report)
    print("BONE_TRAIN_RESULT " + json.dumps({
        "steps": 3, "trainable_count": len(allowed_names),
        "changed_trainable_count": len(changed_bone), "changed_frozen_count": 0,
        "adapter": str(adapter), "report": str(args.report),
    }))


def preflight(args, torch, jt):
    from peft import BoneConfig
    from swift.arguments import SftArguments
    from swift.pipelines.train.sft import SwiftSft

    if not args.model.is_dir() or not (args.model / "model.safetensors").is_file():
        raise FileNotFoundError("The fixed local model snapshot is incomplete")
    rows = [line for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 4:
        raise AssertionError("The approved training JSONL must contain exactly four rows")
    config = BoneConfig(r=2, target_modules=["q_proj", "v_proj"], init_weights=True)
    sft_args = SftArguments(
        model=str(args.model), model_type="qwen2", template="qwen",
        dataset=[str(args.dataset)], split_dataset_ratio=0.0,
        output_dir=str(args.output), add_version=False, tuner_type="bone",
        target_modules=["q_proj", "v_proj"], reft_rank=2, init_weights=True,
        torch_dtype="float32", use_cpu=False, bf16=False, fp16=False,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        max_steps=3, max_length=128, learning_rate=0.001,
        dataset_shuffle=False, train_dataloader_shuffle=False,
        dataset_num_proc=1, dataloader_num_workers=0, check_model=False,
        eval_strategy="no", report_to=[], tf32=False, seed=31, data_seed=31,
    )
    if sft_args.tuner_type != "bone" or config.r != 2:
        raise AssertionError("Public BoNE configuration did not collect as requested")
    print("BONE_PREFLIGHT_RESULT " + json.dumps({
        "swift_sft_class": SwiftSft.__module__ + "." + SwiftSft.__name__,
        "tuner_type": sft_args.tuner_type, "peft_config": type(config).__name__,
        "train_rows": len(rows), "model_config": str(args.model / "config.json"),
        "cuda_device": torch.cuda.get_device_name(),
        "jittor_version": jt.__version__,
    }))


def reload(args, torch, jt, fallback_before):
    from swift import Swift
    from swift.model import get_model_processor

    model, processor = get_model_processor(
        str(args.model), model_type="qwen2", torch_dtype=torch.float32,
        device_map="cuda:0", use_hf=False, download_model=False,
    )
    model = Swift.from_pretrained(model, str(args.adapter), inference_mode=True)
    del processor
    params = dict(model.named_parameters())
    trainable = sorted(name for name, value in params.items() if "bone_block" in name)
    if not trainable or any(value.requires_grad for name, value in params.items()):
        raise AssertionError("Reload did not restore the adapter in inference mode")
    expected = json.loads(args.train_report.read_text())
    if int(expected["pid"]) == os.getpid():
        raise AssertionError("Reload must happen in a new process")
    if trainable != expected["trainable_names"]:
        raise AssertionError("Reloaded BoNE parameter names differ from the trained adapter")
    hashes = {name: digest_tensor(params[name]) for name in trainable}
    expected_hashes = {name: expected["final_sha256"][name] for name in trainable}
    if hashes != expected_hashes:
        raise AssertionError("Reloaded BoNE tensors differ from the saved trained tensors")
    result = {
        "task": "CUDA-31", "phase": "reload", "job_id": os.environ["SLURM_JOB_ID"],
        "node": os.environ["SLURMD_NODENAME"], "pid": os.getpid(),
        "swift_loader": "swift.model.get_model_processor",
        "swift_adapter_loader": "swift.Swift.from_pretrained",
        "adapter": str(args.adapter), "trainable_names": trainable,
        "loaded_sha256": hashes,
        "framework_fallback_count_before": int(fallback_before),
        "framework_fallback_count_after": int(jt.core.backend_fallback_count()),
    }
    if result["framework_fallback_count_before"] != result["framework_fallback_count_after"]:
        raise AssertionError("Jittor backend fallback occurred during reload")
    write_json(args.report, result)
    print("BONE_RELOAD_RESULT " + json.dumps({
        "adapter": str(args.adapter), "loaded_parameters": len(trainable),
        "hash_match": True, "report": str(args.report),
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "train", "reload"))
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--train-report", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.phase in {"preflight", "train"} and not all((args.dataset, args.output)):
        parser.error("preflight/train requires --dataset and --output")
    if args.phase == "reload" and not all((args.adapter, args.train_report)):
        parser.error("reload requires --adapter and --train-report")
    args.repo = args.repo.resolve()
    args.model = args.model.resolve()
    for item in (args.dataset, args.output, args.adapter, args.train_report, args.report):
        if item is not None:
            item.parent.mkdir(parents=True, exist_ok=True)
    if args.phase in {"preflight", "train"}:
        args.dataset = args.dataset.resolve()
        args.output = args.output.resolve()
    else:
        args.adapter = args.adapter.resolve()
        args.train_report = args.train_report.resolve()
    args.report = args.report.resolve()
    if args.phase in {"preflight", "train"} and (args.output == args.repo or args.repo in args.output.parents):
        raise ValueError("Outputs must be outside the repository")
    if args.repo == args.report or args.repo in args.report.parents:
        raise ValueError("Reports must be outside the repository")

    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURMD_NODENAME"):
        raise RuntimeError("Framework imports are allowed only inside the assigned Slurm job")
    sys.path.insert(0, str(args.repo / "tools" / "training"))
    from _ecosystem_runner import _import_torch
    torch = _import_torch("jittor")
    import jittor as jt

    with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        fallback_before = int(jt.core.backend_fallback_count())
        if args.phase == "preflight":
            preflight(args, torch, jt)
        elif args.phase == "train":
            training(args, torch, jt, fallback_before)
        else:
            reload(args, torch, jt, fallback_before)
        jt.sync_all()


if __name__ == "__main__":
    main()
