#!/usr/bin/env python3
"""One-step fixed-gradient oracle for the public Muon and MuonClip classes."""
import argparse
import json
import os
from pathlib import Path
import sys


def load_runtime(mode):
    if mode == "candidate":
        os.environ["JITTOR_TORCH_SHIM"] = "1"
        import jittor as jt
        import torch
        return torch, jt
    os.environ.pop("JITTOR_TORCH_SHIM", None)
    import torch
    return torch, None


def values(tensor):
    sync = getattr(tensor, "sync", None)
    if callable(sync):
        sync()
    data = tensor.detach()
    cpu = getattr(data, "cpu", None)
    if callable(cpu):
        data = cpu()
    return data.numpy().tolist()


def make_parameter(torch, data, grad, device):
    p = torch.tensor(data, dtype=torch.float32, device=device, requires_grad=True)
    p.grad = torch.tensor(grad, dtype=torch.float32, device=device)
    return p


def run_muon(torch, device, moonlight_examples):
    from test_only_import_shims import install_moonlight_logger_if_missing
    injected_logger = install_moonlight_logger_if_missing()
    if moonlight_examples:
        sys.path.insert(0, str(Path(moonlight_examples).resolve()))
    from toy_train import Muon

    matrix = make_parameter(torch, [[0.2, -0.1, 0.4], [0.3, 0.5, -0.2]],
                             [[0.4, 0.1, -0.3], [-0.2, 0.6, 0.5]], device)
    vector = make_parameter(torch, [0.25, -0.4, 0.15], [0.3, -0.1, 0.2], device)
    optimizer = Muon(lr=0.01, wd=0.02, muon_params=[matrix], adamw_params=[vector], ns_steps=5)
    optimizer.step()
    matrix_state = optimizer.state[matrix]
    vector_state = optimizer.state[vector]
    if not matrix_state.get("use_muon") or vector_state.get("use_muon"):
        raise AssertionError("Muon public class did not separate Muon and backup parameter routes")
    if matrix_state.get("momentum_buffer") is None or vector_state.get("step") != 1:
        raise AssertionError("Muon public step did not advance both optimizer routes")
    final_matrix, final_vector = values(matrix), values(vector)
    if final_matrix == [[0.2, -0.1, 0.4], [0.3, 0.5, -0.2]] or final_vector == [0.25, -0.4, 0.15]:
        raise AssertionError("Muon public step produced no parameter update")
    return {"optimizer_class": type(optimizer).__name__, "step_count": 1,
            "muon_parameter_updated": True, "backup_parameter_updated": True,
            "test_only_noop_loguru_injected": injected_logger,
            "muon_matrix": final_matrix, "backup_vector": final_vector}


def make_clip_optimizer(torch, q, other, *, enabled):
    from swift.optimizers.muonclip import MuonClip
    optimizer = MuonClip([
        {"params": [q], "lr": 0.01, "momentum": 0.8, "weight_decay": 0.02,
         "newton_schulz_steps": 5, "qk_clip_tau": 0.5,
         "qk_clip_enabled": enabled, "rms_scale_factor": 0.2,
         "apply_muon": True, "is_qk": True},
        {"params": [other], "lr": 0.01, "momentum": 0.8, "weight_decay": 0.02,
         "newton_schulz_steps": 5, "qk_clip_tau": 0.5,
         "qk_clip_enabled": enabled, "rms_scale_factor": 0.2,
         "apply_muon": True, "is_qk": False},
    ], lr=0.01, momentum=0.8, weight_decay=0.02,
       newton_schulz_steps=5, qk_clip_tau=0.5, qk_clip_enabled=enabled,
       rms_scale_factor=0.2)
    return optimizer


def run_muonclip(torch, device):
    q0 = [[0.25, -0.15], [0.35, 0.45]]
    qgrad = [[0.4, -0.2], [0.1, 0.5]]
    o0 = [[-0.2, 0.1], [0.3, -0.4]]
    ograd = [[0.2, 0.3], [-0.5, 0.1]]
    q_clip = make_parameter(torch, q0, qgrad, device)
    other_clip = make_parameter(torch, o0, ograd, device)
    opt_clip = make_clip_optimizer(torch, q_clip, other_clip, enabled=True)
    max_logits, tau = 8.0, 0.5
    opt_clip.step(max_logits=max_logits)

    q_plain = make_parameter(torch, q0, qgrad, device)
    other_plain = make_parameter(torch, o0, ograd, device)
    opt_plain = make_clip_optimizer(torch, q_plain, other_plain, enabled=False)
    opt_plain.step(max_logits=max_logits)

    clipped, plain = values(q_clip), values(q_plain)
    factor = (tau / max_logits) ** 0.5
    expected = [[x * factor for x in row] for row in plain]
    max_route_error = max(abs(clipped[i][j] - expected[i][j])
                          for i in range(len(clipped)) for j in range(len(clipped[0])))
    if max_route_error > 2e-4:
        raise AssertionError("MuonClip dedicated QK clip scaling mismatch: {}".format(max_route_error))
    if opt_clip.state[q_clip].get("step") != 1 or values(other_clip) == o0:
        raise AssertionError("MuonClip public step failed its optimizer-state/update checks")
    if clipped == plain:
        raise AssertionError("MuonClip clipping branch did not change the QK parameter")
    return {"optimizer_class": type(opt_clip).__name__, "step_count": 1,
            "qk_clip_enabled": True, "is_qk_group": True,
            "max_logits": max_logits, "qk_clip_tau": tau,
            "expected_gamma_sqrt": factor, "dedicated_clip_branch_effect_verified": True,
            "max_clip_formula_abs_error": max_route_error,
            "qk_parameter": clipped, "non_qk_parameter": values(other_clip)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("muon", "muonclip"), required=True)
    parser.add_argument("--mode", choices=("native", "candidate"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--moonlight-examples", default=os.environ.get("CUDA30_MOONLIGHT_EXAMPLES"))
    args = parser.parse_args()
    torch, jt = load_runtime(args.mode)
    torch_origin = str(Path(torch.__file__).resolve())
    if args.mode == "native":
        overlay = os.environ.get("CUDA30_SITE")
        if overlay and Path(torch_origin).is_relative_to(Path(overlay).resolve()):
            raise RuntimeError("Native oracle imported torch from the Jittor candidate overlay")
        if getattr(torch, "_jittor_torch_shim_placeholder", False):
            raise RuntimeError("Native oracle imported the Jittor Torch shim")
    if args.device:
        device = args.device
    else:
        device = "cuda" if args.mode == "candidate" else "cpu"
    if args.mode == "candidate":
        if jt is None:
            raise AssertionError("Missing Jittor runtime")
        with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
            if args.algorithm == "muon":
                result = run_muon(torch, device, args.moonlight_examples)
            else:
                result = run_muonclip(torch, device)
            jt.sync_all()
            result["fallback_count"] = int(jt.core.backend_fallback_count())
        if result["fallback_count"] != 0:
            raise AssertionError("Jittor backend fallback occurred during optimizer reference")
        result["device"] = "cuda"
        result["runtime"] = "jittor-compat"
    else:
        if args.algorithm == "muon":
            result = run_muon(torch, device, args.moonlight_examples)
        else:
            result = run_muonclip(torch, device)
        result["device"] = device
        result["runtime"] = "native-torch"
    result.update(algorithm=args.algorithm, dtype="float32")
    result["torch_module"] = torch_origin
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
