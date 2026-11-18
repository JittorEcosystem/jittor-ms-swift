"""Bounded Adapter integration probe. Framework work is Slurm-compute only."""
import argparse
import base64
from contextlib import ExitStack
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys
import traceback
import types

ROOT = Path(__file__).resolve().parents[2]
PIN = "67e6ac991ea8960022966863b8dbef7d98dd6fe4"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def installation(name):
    dist = metadata.distribution(name)
    files = {}
    for entry in dist.files or ():
        if entry.hash is None:
            continue
        path = Path(dist.locate_file(entry))
        raw = path.read_bytes()
        actual = base64.urlsafe_b64encode(hashlib.new(entry.hash.mode, raw).digest()).decode().rstrip("=")
        assert actual == entry.hash.value, (name, str(entry))
        files[str(entry)] = hashlib.sha256(raw).hexdigest()
    assert files
    return {"version": dist.version, "metadata_directory": str(dist._path),
            "direct_url": json.loads(dist.read_text("direct_url.json") or "{}"),
            "record_sha256": digest(Path(dist._path) / "RECORD"), "files_sha256": files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["jittor", "torch"])
    parser.add_argument("phase", choices=["save", "reload", "train"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--saved", type=Path)
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURMD_NODENAME"), "compute allocation required"
    assert os.environ.get("SLURM_STEP_ID") not in (None, "batch", "extern"), "exclusive compute step required"
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"backend": args.backend, "phase": args.phase, "pid": os.getpid(),
              "job_id": os.environ["SLURM_JOB_ID"], "step_id": os.environ["SLURM_STEP_ID"],
              "node": os.environ["SLURMD_NODENAME"], "status": "started"}
    write(args.output / "runtime.json", report)
    jt = None
    try:
        manifest_path = Path(__file__).with_name("portable-source-manifest.json")
        manifest = json.loads(manifest_path.read_text())
        for name, expected in manifest["files_sha256"].items():
            assert digest(ROOT / name) == expected, "task source changed: " + name
        report["source_identity"] = {"baseline": manifest["baseline"],
                                     "manifest_sha256": digest(manifest_path)}
        model_file = Path(os.environ["ADAPTER_MODEL"]) / "model.safetensors"
        old_file = Path(os.environ["ADAPTER_OLD_ARRAYS"])
        assert digest(model_file) == "9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad"
        assert digest(old_file) == "3ba5fa3d0b739b12a2842f0de6977575391ea71793be74de38d4c4a2d678036c"
        report["model_sha256"] = digest(model_file)
        report["historical_arrays_sha256"] = digest(old_file)
        config = json.loads((ROOT / "compatibility.json").read_text())
        report["expected_framework_commit"] = PIN
        report["integration_declared_framework_commit"] = config["framework_source_commit"]
        report["recipe_variant"] = "task-local compat constructor repair; not acceptance at original507"
        report["recipe_versions"] = {name: metadata.version(name) for name in config["recipe_versions"]}
        assert report["recipe_versions"] == config["recipe_versions"], report["recipe_versions"]
        report["installations_before"] = {name: installation(name) for name in
                                           (["jittor", "jittor-compat", "ms-swift", "jittor-ms-swift"]
                                            if args.backend == "jittor" else ["ms-swift", "torch"])}
        if args.backend == "jittor":
            for name in ("jittor", "jittor-compat"):
                assert report["installations_before"][name]["direct_url"]["vcs_info"]["commit_id"] == PIN
            os.environ["JITTOR_TORCH_SHIM"] = "1"
            import jittor as jt
        else:
            os.environ.pop("JITTOR_TORCH_SHIM", None)
        import numpy as np
        import torch
        assert hasattr(torch, "_torch_compat_install_context") == (args.backend == "jittor")
        if jt is not None:
            assert issubclass(torch.Tensor, jt.Var)
        else:
            assert torch.Tensor.__module__.startswith("torch")
            assert not any(name.startswith("jittor") for name in sys.modules)
        report["torch_origin"] = torch.__file__
        report["tensor_owner"] = torch.Tensor.__module__
        report["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        sys.path.insert(0, str(ROOT / "tools"))
        from portable_inventory import verify_installed
        import swift
        report["swift_source_before"] = verify_installed(Path(swift.__file__).resolve().parent)
        with ExitStack() as stack:
            if jt is not None:
                from jittor._runtime.fallback import forbid_backend_fallbacks
                stack.enter_context(jt.runtime.scope(use_cuda=1, backend_fallback="error"))
                stack.enter_context(forbid_backend_fallbacks())
                report["fallback_before"] = int(jt.core.backend_fallback_count())
            else:
                report["fallback_before"] = None
            assert torch.cuda.is_available()
            report["gpu"] = torch.cuda.get_device_name()
            torch.manual_seed(0)
            np.random.seed(0)
            if jt is not None:
                jt.set_global_seed(0)
            from swift.arguments import SftArguments
            from swift.pipelines.train.sft import SwiftSft
            from swift.trainers import TrainerFactory
            from swift.tuners import Swift

            fixture = {"input_ids": [3, 2, 3, 4, 5, 6, 7, 8],
                       "labels": [-100, -100, 3, 4, 5, 6, 7, 8]}
            fixture_path = args.output / "fixed-token-fixture.jsonl"
            fixture_path.write_text(json.dumps(fixture) + "\n")
            sft_args = SftArguments(
                model=os.environ["ADAPTER_MODEL"], model_type="qwen2", template="qwen",
                dataset=[str(fixture_path)],
                tuner_type="adapter", adapter_length=32, adapter_act="gelu", torch_dtype="float32",
                attn_impl="eager", fp16=False, bf16=False, max_steps=1,
                per_device_train_batch_size=1, gradient_accumulation_steps=1,
                learning_rate=0.01, weight_decay=0.0, optim="sgd", max_grad_norm=0.0,
                lr_scheduler_type="constant", warmup_ratio=0, seed=0, data_seed=0,
                gradient_checkpointing=False, dataloader_num_workers=0, dataloader_pin_memory=False,
                train_dataloader_shuffle=False, dataset_num_proc=1, report_to=[],
                output_dir=str(args.output / "trainer"), add_version=False,
                save_strategy="no", eval_strategy="no", logging_steps=1,
                check_model=False, use_logits_to_keep=False,
            )
            pipeline = SwiftSft(sft_args)
            base = pipeline.model.to("cuda:0")
            base.eval()
            arrays = {}
            placement = []

            def array(value, label):
                assert isinstance(value, torch.Tensor), (label, type(value))
                assert value.device.type == "cuda", (label, value.device)
                placement.append({"label": label, "device": str(value.device), "shape": list(value.shape)})
                result = np.array(value.detach().float().cpu().numpy(), copy=True)
                assert np.isfinite(result).all(), label
                return result

            def hashes(model, adapter=None):
                return {name: hashlib.sha256(np.ascontiguousarray(array(p, "hash/" + name)).tobytes()).hexdigest()
                        for name, p in model.named_parameters()
                        if adapter is None or ("adapter_default" in name) == adapter}

            inputs = {"input_ids": torch.tensor([[3, 2, 3, 4, 5, 6, 7, 8]], device="cuda:0"),
                      "attention_mask": torch.ones((1, 8), dtype=torch.long, device="cuda:0"),
                      "labels": torch.tensor([[-100, -100, 3, 4, 5, 6, 7, 8]], device="cuda:0")}
            for name, value in inputs.items():
                arrays["input/" + name] = array(value, "input/" + name)

            # Both fresh-process paths must execute and synchronize the same
            # base CUDA forward before adapter construction. Save previously
            # did so for its base/deactivated oracle; reload skipped it.
            if args.phase in ("save", "reload"):
                with torch.no_grad():
                    arrays["base"] = array(base(**inputs, use_cache=False).logits, "base")
            if args.phase == "reload":
                assert args.saved is not None
                model = Swift.from_pretrained(base, str(args.saved), inference_mode=True)
            else:
                model = pipeline.prepare_model(sft_args, base, template=pipeline.template)
                with np.load(os.environ["ADAPTER_OLD_ARRAYS"], allow_pickle=False) as old:
                    expected = {key.removeprefix("2/param/"): old[key] for key in old.files if key.startswith("2/param/")}
                parameters = dict(model.named_parameters())
                assert len(expected) == 96
                assert {n for n, p in parameters.items() if p.requires_grad} == set(expected)
                with torch.no_grad():
                    for name, value in expected.items():
                        target = parameters[name]
                        assert tuple(target.shape) == value.shape
                        target.copy_(torch.tensor(value, dtype=torch.float32, device="cuda:0"))
            model.to("cuda:0")
            model.eval()
            adapter_params = {n: p for n, p in model.named_parameters() if "adapter_default" in n}
            assert len(adapter_params) == 96
            assert sum(type(m).__name__ == "AdapterModule" for m in model.modules()) == 24
            assert all(p.device.type == "cuda" and p.dtype == torch.float32 for p in model.parameters())
            report["initial_parameter_sha256"] = hashes(model)
            report["base_hash_before"] = hashes(model, False)
            report["adapter_hash_before"] = hashes(model, True)
            report["trainable_names"] = [n for n, p in model.named_parameters() if p.requires_grad]
            report["adapter_names"] = list(adapter_params)
            report["model_devices"] = sorted({str(p.device) for p in model.parameters()})

            if args.phase in ("save", "reload"):
                with torch.no_grad():
                    arrays["active"] = array(model(**inputs, use_cache=False).logits, "active")
                    if args.phase == "save":
                        model.deactivate_adapter("default")
                        arrays["deactivated"] = array(model(**inputs, use_cache=False).logits, "deactivated")
                        model.activate_adapter("default")
                        arrays["reactivated"] = array(model(**inputs, use_cache=False).logits, "reactivated")
                        np.testing.assert_allclose(arrays["base"], arrays["deactivated"], atol=1e-5, rtol=1e-5)
                        np.testing.assert_allclose(arrays["active"], arrays["reactivated"], atol=1e-5, rtol=1e-5)
                        assert np.max(np.abs(arrays["active"] - arrays["deactivated"])) > 0
                if args.phase == "save":
                    model.save_pretrained(str(args.output / "saved"))
                    report["saved_files"] = {str(p.relative_to(args.output / "saved")): digest(p)
                                             for p in (args.output / "saved").rglob("*") if p.is_file()}
            else:
                assert len(report["trainable_names"]) == 96
                dataset = [json.loads(line) for line in fixture_path.read_text().splitlines() if line.strip()]
                assert dataset == [fixture]
                trainer = TrainerFactory.get_trainer_cls(sft_args)(
                    model=model, args=sft_args.training_args, template=pipeline.template,
                    train_dataset=dataset, eval_dataset=None)
                report["trainer_class"] = type(trainer).__module__ + "." + type(trainer).__qualname__
                original_loss = trainer.compute_loss

                def observe_loss(active_model, batch, *positional, **keyword):
                    for name in ("input_ids", "labels", "attention_mask"):
                        arrays["trainer_input/" + name] = array(batch[name], "trainer_input/" + name)
                    result = original_loss(active_model, batch, *positional, **keyword)
                    arrays["loss"] = array(result[0] if isinstance(result, tuple) else result, "loss")
                    return result

                trainer.compute_loss = observe_loss

                def observe_forward(module, arguments, output):
                    arrays["logits"] = array(output.logits, "logits")

                hook = model.register_forward_hook(observe_forward)
                trainer.create_optimizer()
                optimizer = trainer.optimizer
                assert type(optimizer).__name__ == "SGD", type(optimizer)
                report["optimizer_class"] = type(optimizer).__module__ + "." + type(optimizer).__qualname__
                for group in optimizer.param_groups:
                    assert group["lr"] == 0.01 and group.get("momentum", 0) == 0 and group["weight_decay"] == 0
                original_step = optimizer.step
                report["optimizer_steps"] = 0

                def observe_step(_optimizer, *positional, **keyword):
                    for name, parameter in adapter_params.items():
                        assert parameter.grad is not None, name
                        arrays["grad/" + name] = array(parameter.grad, "grad/" + name)
                    value = original_step(*positional, **keyword)
                    for name, parameter in adapter_params.items():
                        arrays["param/" + name] = array(parameter, "param/" + name)
                    report["optimizer_steps"] += 1
                    return value

                optimizer.step = types.MethodType(observe_step, optimizer)
                trainer.train()
                hook.remove()
                assert trainer.state.global_step == report["optimizer_steps"] == 1
                report["global_step"] = trainer.state.global_step
                report["adapter_hash_after"] = hashes(model, True)
                report["updated_parameters"] = sum(report["adapter_hash_before"][n] != h
                                                    for n, h in report["adapter_hash_after"].items())
                assert report["updated_parameters"] > 0
                assert sum(float(np.square(v.astype("float64")).sum()) for k, v in arrays.items() if k.startswith("grad/")) > 0
            report["base_hash_after"] = hashes(model, False)
            assert report["base_hash_after"] == report["base_hash_before"]
            if jt is not None:
                jt.sync_all()
                report["fallback_after"] = int(jt.core.backend_fallback_count())
                assert report["fallback_after"] == report["fallback_before"]
            else:
                torch.cuda.synchronize()
                report["fallback_after"] = None
            np.savez(args.output / "observations.npz", **arrays)
            write(args.output / "placement.json", placement)
            report["arrays_sha256"] = digest(args.output / "observations.npz")
            report["placement_sha256"] = digest(args.output / "placement.json")
        report["swift_source_after"] = verify_installed(Path(swift.__file__).resolve().parent)
        assert report["swift_source_before"] == report["swift_source_after"]
        report["installations_after"] = {name: installation(name) for name in report["installations_before"]}
        assert report["installations_after"] == report["installations_before"]
        report["status"] = "passed"
    except BaseException:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        if jt is not None:
            report["fallback_at_exit"] = int(jt.core.backend_fallback_count())
        write(args.output / "runtime.json", report)


if __name__ == "__main__":
    main()
