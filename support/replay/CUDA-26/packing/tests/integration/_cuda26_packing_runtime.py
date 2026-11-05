"""Shared runtime for the task-local CUDA-26 packing regressions."""

import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys


CORE_COMMIT = "507742d6c03fcad9a8609d078811dc5c4f7eea00"
SWIFT_COMMIT = "ff5128777dd3dc5538f1a95fbcc29442c327d7d2"
DATA_SHA256 = "f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af"
BASE_MODEL_SHA256 = "9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad"
OLD_ADAPTER_SHA256 = "54eb116adeae01f1005d8e29afea43d06de584775d119f0531078c743b615622"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_cuda_varlen_attention(torch):
    """Check packed segment boundaries, CUDA outputs, and gradients against a direct oracle."""
    import flash_attn

    assert getattr(flash_attn, "_jittor_flash_attn_stub", False), \
        "CUDA-26 requires the versioned Jittor FlashAttention compatibility surface"
    overlay = Path(os.environ["CUDA26_FLASH_ATTN_OVERLAY"]).resolve()
    assert Path(flash_attn.__file__).resolve().is_relative_to(overlay), flash_attn.__file__
    assert metadata.version("flash-attn") == "2.7.4.post1"
    q = torch.tensor(
        [[0.2, -0.1, 0.3, 0.4], [0.5, 0.1, -0.2, 0.2],
         [-0.4, 0.2, 0.1, 0.3], [0.3, 0.6, -0.1, 0.2],
         [0.1, -0.3, 0.4, 0.2]], dtype=torch.float32, device="cuda").reshape(5, 1, 4)
    k = torch.tensor(
        [[0.1, 0.2, 0.3, -0.2], [0.2, -0.4, 0.1, 0.3],
         [0.5, 0.1, -0.2, 0.2], [-0.3, 0.2, 0.4, 0.1],
         [0.2, 0.1, -0.5, 0.4]], dtype=torch.float32, device="cuda").reshape(5, 1, 4)
    v = torch.tensor(
        [[0.3, 0.2, 0.1, -0.1], [-0.2, 0.4, 0.5, 0.1],
         [0.4, -0.1, 0.2, 0.3], [0.1, 0.5, -0.3, 0.2],
         [-0.4, 0.2, 0.3, 0.1]], dtype=torch.float32, device="cuda").reshape(5, 1, 4)
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32, device="cuda")

    output = flash_attn.flash_attn_varlen_func(
        q, k, v, cu_seqlens, cu_seqlens, 3, 3, dropout_p=0.0,
        softmax_scale=0.5, causal=False)
    reference = []
    for start, end in ((0, 2), (2, 5)):
        scores = torch.matmul(q_ref[start:end, 0], k_ref[start:end, 0].transpose(0, 1)) * 0.5
        reference.append(torch.matmul(torch.softmax(scores, dim=-1), v_ref[start:end, 0]))
    reference = torch.cat(reference, dim=0).unsqueeze(1)
    assert str(output.device).startswith("cuda") and tuple(output.shape) == (5, 1, 4)
    assert torch.allclose(output, reference, atol=1e-5, rtol=1e-5), \
        "varlen output differs from independent block-diagonal CUDA reference"
    weights = torch.tensor(
        [[0.3, -0.2, 0.1, 0.4], [0.2, 0.5, -0.1, 0.3],
         [-0.4, 0.1, 0.2, 0.3], [0.5, -0.2, 0.4, 0.1],
         [0.1, 0.3, -0.5, 0.2]], dtype=torch.float32, device="cuda").reshape(5, 1, 4)
    (output * weights).sum().backward()
    (reference * weights).sum().backward()
    for actual, expected in ((q.grad, q_ref.grad), (k.grad, k_ref.grad), (v.grad, v_ref.grad)):
        assert actual is not None and torch.isfinite(actual).all().item()
        assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5), \
            "varlen CUDA gradient differs from independent block-diagonal reference"

    backend = flash_attn.flashattn_jittor_backend()
    implementation = (
        "Jittor SDPA math backend; non-fused local compatibility configuration"
        if backend == "math" else "native Jittor FlashAttention backend: " + str(backend))
    return {
        "flash_attention_module_origin": str(Path(flash_attn.__file__).resolve()),
        "flash_attention_distribution_version": metadata.version("flash-attn"),
        "flash_attention_backend": backend,
        "flash_attention_implementation": implementation,
        "varlen_cu_seqlens": [0, 2, 5],
        "varlen_cuda_output_shape": list(output.shape),
        "varlen_cuda_gradient_reference": "q/k/v allclose atol=rtol=1e-5",
    }


def run_sft(monkeypatch, case_name, output_dir, before_sft=None):
    repo = Path(os.environ["CUDA26_REPO_ROOT"]).resolve()
    model = Path(os.environ["CUDA26_MODEL_DIR"]).resolve()
    dataset = Path(os.environ["CUDA26_DATASET"]).resolve()
    checkpoint = Path(os.environ["CUDA26_CHECKPOINT"]).resolve()
    swift_source = Path(os.environ["CUDA26_SWIFT_SOURCE"]).resolve()
    output_dir = Path(output_dir).resolve()
    receipt_path = Path(os.environ["CUDA26_RECEIPT"]).resolve()

    assert sha256(dataset) == DATA_SHA256
    assert sha256(model / "model.safetensors") == BASE_MODEL_SHA256
    assert sha256(checkpoint / "adapter_model.safetensors") == OLD_ADAPTER_SHA256
    assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == os.environ[
        "CUDA26_EXPECTED_REPO_COMMIT"
    ]
    assert subprocess.check_output(["git", "-C", str(swift_source), "rev-parse", "HEAD"], text=True).strip() == SWIFT_COMMIT

    assert metadata.version("ms-swift") == "4.5.2"

    os.environ["JITTOR_TORCH_SHIM"] = "1"
    import jittor as jt
    import torch

    assert getattr(torch, "__name__", None) == "jittor" or hasattr(torch, "_torch_compat_install_context")
    from _ecosystem_runner import _activate_package_site
    _activate_package_site()
    from protocol_runtime import _distribution_identity
    compatibility = json.loads((repo / "compatibility.json").read_text())
    compat_pin = compatibility["framework_source_commit"]
    core_identity = _distribution_identity("jittor", jt.__file__, compat_pin, dist=metadata.distribution("jittor"))
    import jittor.compat as jt_compat
    compat_identity = _distribution_identity(
        "jittor-compat", jt_compat.__file__, compat_pin, dist=metadata.distribution("jittor-compat"))
    actual_core = core_identity["commit"]
    assert actual_core == CORE_COMMIT and compat_identity["commit"] == CORE_COMMIT

    scope = jt.runtime.scope(use_cuda=1, backend_fallback="error")
    scope.__enter__()
    try:
        fallback_before = int(jt.core.backend_fallback_count())
        probe = torch.ones(1, device="cuda")
        if hasattr(probe, "sync"):
            probe.sync()
        assert str(probe.device).startswith("cuda")
        device = torch.cuda.get_device_name()
        attention_evidence = _assert_cuda_varlen_attention(torch)

        from swift import SftArguments, sft_main

        args = SftArguments(
            model=str(model),
            model_type="qwen2",
            template="qwen",
            dataset=[str(dataset)],
            split_dataset_ratio=0.0,
            output_dir=str(output_dir),
            resume_from_checkpoint=str(checkpoint),
            max_steps=3,
            save_steps=1,
            logging_steps=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            num_train_epochs=3,
            learning_rate=1e-4,
            seed=1234,
            data_seed=1234,
            torch_dtype="bfloat16",
            bf16=True,
            fp16=False,
            attn_impl="flash_attn",
            max_length=64,
            packing=True,
            padding_free=True,
            packing_length=64,
            packing_strategy="binpack",
            packing_num_proc=1,
            dataset_num_proc=1,
            load_from_cache_file=False,
            tuner_type="lora",
            report_to=["none"],
            dataloader_num_workers=0,
            strict=False,
        )
        assert args.packing is True and args.padding_free is True
        if before_sft is not None:
            before_sft(monkeypatch)

        result = sft_main(args)
        last_checkpoint = Path(result["last_model_checkpoint"])
        state = json.loads((last_checkpoint / "trainer_state.json").read_text())
        assert int(state["global_step"]) == 3, f"expected resumed step 3, got {state.get('global_step')}"
        losses = [float(row["loss"]) for row in state.get("log_history", []) if "loss" in row]
        assert losses and all(torch.isfinite(torch.tensor(value)).item() for value in losses)

        from safetensors.torch import load_file

        old_adapter = load_file(str(checkpoint / "adapter_model.safetensors"), device="cpu")
        new_adapter = load_file(str(last_checkpoint / "adapter_model.safetensors"), device="cpu")
        changed = [key for key, value in old_adapter.items() if key in new_adapter and not torch.equal(value, new_adapter[key])]
        assert changed, "continuation did not update any saved adapter tensor"

        jt.sync_all()
        fallback_after = int(jt.core.backend_fallback_count())
        assert fallback_after == fallback_before, f"backend fallback changed: {fallback_before}->{fallback_after}"

        record = {
            "case": case_name,
            "new_repository_commit": os.environ["CUDA26_EXPECTED_REPO_COMMIT"],
            "core_commit": actual_core,
            "compat_commit": compat_identity["commit"],
            "compatibility_pin": compat_pin,
            "training_protocol_pin": json.loads((repo / "support/training-protocol.json").read_text())["framework_source_commit"],
            "swift_commit": SWIFT_COMMIT,
            "swift_version": metadata.version("ms-swift"),
            "device": device,
            "model": str(model),
            "model_weights_sha256": BASE_MODEL_SHA256,
            "dataset": str(dataset),
            "dataset_sha256": DATA_SHA256,
            "checkpoint": str(checkpoint),
            "checkpoint_adapter_sha256": OLD_ADAPTER_SHA256,
            "resume_target_global_step": int(state["global_step"]),
            "finite_loss_history": losses,
            "changed_adapter_tensors": changed,
            "fallback_before": fallback_before,
            "fallback_after": fallback_after,
            "last_checkpoint": str(last_checkpoint),
            "status": "passed",
        }
        record.update(attention_evidence)
        if before_sft is not None and hasattr(before_sft, "after_sft"):
            before_sft.after_sft()
        if before_sft is not None and hasattr(before_sft, "evidence"):
            record.update(before_sft.evidence)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        return record
    finally:
        scope.__exit__(None, None, None)
