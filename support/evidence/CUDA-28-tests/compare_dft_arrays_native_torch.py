"""Compare saved Jittor/CUDA DFT inputs against a real native PyTorch oracle.

Run with the pinned native-torch directory first on PYTHONPATH and Python's
site initialization disabled, as in the recorded CUDA-28 audit command.
"""

import json
import os
import platform
import socket
import sys

import numpy as np
import torch
import torch.nn.functional as F


if hasattr(torch, "_torch_compat_install_context") or not torch.Tensor.__module__.startswith("torch"):
    raise RuntimeError("Expected native PyTorch tensors, not the Jittor compatibility shim")

archive_path = sys.argv[1]
data = np.load(archive_path)
logits_np = data["logits_fp32"].copy()
labels_np = data["shifted_labels"].copy()
candidate_dft = data["actual_dft"].copy()
candidate_ce = data["captured_helper_ce"].copy() if "captured_helper_ce" in data.files else None

logits32 = torch.from_numpy(logits_np)
labels = torch.from_numpy(labels_np).long()
ce32 = F.cross_entropy(logits32, labels, ignore_index=-100, reduction="none")
dft32 = ce32 * torch.exp(-ce32)
ce64 = F.cross_entropy(logits32.double(), labels, ignore_index=-100, reduction="none")
dft64 = ce64 * torch.exp(-ce64)

active = labels_np != -100
delta32 = np.abs(candidate_dft - dft32.numpy())
delta64 = np.abs(candidate_dft - dft64.numpy())
result = {
    "torch_version": torch.__version__,
    "torch_path": torch.__file__,
    "torch_module": torch.Tensor.__module__,
    "python_executable": sys.executable,
    "python_version": sys.version,
    "hostname": socket.gethostname(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "platform": platform.platform(),
    "device": "cpu",
    "archive": archive_path,
    "logits_shape": list(logits_np.shape),
    "active_tokens": int(active.sum()),
    "max_absolute_candidate_vs_native_fp32_dft": float(delta32[active].max()),
    "max_absolute_candidate_vs_native_fp64_dft": float(delta64[active].max()),
    "tokens": [],
}
for i, target in enumerate(labels_np):
    result["tokens"].append({
        "index": i,
        "active": bool(target != -100),
        "label": int(target),
        "candidate_helper_ce": None if candidate_ce is None else float(candidate_ce[i]),
        "candidate_dft": float(candidate_dft[i]),
        "native_torch_fp32_ce": float(ce32[i]),
        "native_torch_fp32_dft": float(dft32[i]),
        "native_torch_fp64_ce": float(ce64[i]),
        "native_torch_fp64_dft": float(dft64[i]),
        "candidate_minus_native_fp32_dft": float(candidate_dft[i] - dft32[i]),
        "candidate_minus_native_fp64_dft": float(candidate_dft[i] - dft64[i]),
        "native_fp32_minus_native_fp64_dft": float(dft32[i] - dft64[i]),
    })
print(json.dumps(result, indent=2, sort_keys=True))
