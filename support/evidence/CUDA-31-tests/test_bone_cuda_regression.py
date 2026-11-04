"""New CUDA regression for the public Swift/PEFT BoNE adapter path.

This is task-added coverage: the pinned upstream snapshot has no BoNE-specific
test case. Run only in a Slurm CUDA allocation with the Jittor Torch shim.
"""

import hashlib
import os

import pytest


def _digest(value):
    import numpy as np

    raw = np.ascontiguousarray(value.detach().cpu().numpy()).tobytes()
    return hashlib.sha256(raw).hexdigest()


def test_public_bone_adapter_cuda_gradient_update_and_reload(tmp_path):
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURMD_NODENAME"):
        pytest.skip("BoNE device regression requires a Slurm CUDA allocation")

    from _ecosystem_runner import _import_torch

    torch = _import_torch("jittor")
    import jittor as jt
    from peft import BoneConfig
    from swift import Swift

    class TinyProjection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, hidden):
            return self.q_proj(hidden)

    with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
        assert torch.cuda.is_available()
        torch.manual_seed(31)
        model = TinyProjection().to("cuda:0")
        base_parameters = dict(model.named_parameters())
        base_before = {name: _digest(parameter) for name, parameter in base_parameters.items()}
        fallback_before = int(jt.core.backend_fallback_count())
        wrapped = Swift.prepare_model(
            model,
            BoneConfig(r=2, target_modules=["q_proj"], init_weights=True),
        )
        parameters = dict(wrapped.named_parameters())
        trainable = {
            name: parameter for name, parameter in parameters.items()
            if parameter.requires_grad
        }
        assert trainable
        assert all("bone_block" in name for name in trainable)
        assert all(parameter.device.type == "cuda" for parameter in parameters.values())
        assert all(parameter.dtype == torch.float32 for parameter in parameters.values())

        adapter_before = {name: _digest(parameter) for name, parameter in trainable.items()}
        optimizer = torch.optim.SGD(trainable.values(), lr=0.05)
        optimizer.zero_grad()
        inputs = torch.randn(3, 4, dtype=torch.float32, device="cuda:0")
        targets = torch.randn(3, 4, dtype=torch.float32, device="cuda:0")
        loss = (wrapped(inputs) - targets).pow(2).mean()
        loss.backward()
        gradients = {}
        for name, parameter in trainable.items():
            grad = parameter.grad
            assert grad is not None, name
            assert bool(torch.isfinite(grad).all().item()), name
            maximum = float(grad.detach().abs().max().cpu().item())
            assert maximum > 0, name
            gradients[name] = maximum
        optimizer.step()
        adapter_after = {name: _digest(parameter) for name, parameter in trainable.items()}
        assert all(adapter_before[name] != adapter_after[name] for name in trainable)
        base_after = {name: _digest(parameter) for name, parameter in base_parameters.items()}
        assert base_after == base_before

        wrapped.save_pretrained(str(tmp_path))
        torch.manual_seed(31)
        restored = Swift.from_pretrained(
            TinyProjection().to("cuda:0"), str(tmp_path), inference_mode=True,
        )
        restored_parameters = dict(restored.named_parameters())
        restored_trainable_names = sorted(
            name for name in restored_parameters if "bone_block" in name
        )
        assert restored_trainable_names == sorted(trainable)
        assert all(not parameter.requires_grad for parameter in restored_parameters.values())
        assert {
            name: _digest(restored_parameters[name]) for name in trainable
        } == adapter_after
        fallback_after = int(jt.core.backend_fallback_count())
        assert fallback_after == fallback_before
        jt.sync_all()

        print({
            "classification": "new task-added regression; not an upstream official case",
            "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "node": os.environ["SLURMD_NODENAME"],
            "device": torch.cuda.get_device_name(),
            "trainable_parameters": sorted(trainable),
            "gradient_max_abs_by_parameter": gradients,
            "updated_parameters": len(trainable),
            "frozen_base_parameter_count": len(base_before),
            "checkpoint_reload_hash_match": True,
            "fallback_count_before": fallback_before,
            "fallback_count_after": fallback_after,
        })
