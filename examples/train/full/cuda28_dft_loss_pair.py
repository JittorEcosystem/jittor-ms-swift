"""Run the pinned public DFT helper on identical fixed logits on both runtimes."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def fixed_inputs():
    logits = torch.arange(170, dtype=torch.float32).reshape(2, 5, 17) / 31.0 - 2.0
    labels = torch.tensor([[1, 3, 4, 5, 6], [2, 7, 8, 9, 10]], dtype=torch.long)
    return logits, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("native", "candidate"))
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()

    logits, labels = fixed_inputs()
    if args.stage == "candidate":
        from swift.trainers.utils import per_token_loss_func

        if not torch.cuda.is_available():
            raise RuntimeError("candidate DFT loss probe requires a CUDA device")
        logits = logits.cuda()
        labels = labels.cuda()
        actual = per_token_loss_func(SimpleNamespace(logits=logits), labels, enable_dft_loss=True)
        implementation = "pinned swift.trainers.utils.per_token_loss_func"
    else:
        # Independent native-PyTorch oracle for the equation in the pinned
        # public helper: shifted-token CE, then CE * exp(-CE) with detached
        # target probability. Avoid importing Swift so this stage cannot load
        # the Jittor Torch shim as a side effect.
        shifted_labels = torch.roll(labels, shifts=-1, dims=-1).reshape(-1)
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            shifted_labels,
            ignore_index=-100,
            reduction="none",
        )
        with torch.no_grad():
            target_probs = torch.exp(-ce)
        actual = ce * target_probs
        implementation = "native torch.nn.functional.cross_entropy × exp(-CE)"
        if "native-torch/torch/" not in str(torch.__file__) or torch.__version__ != "2.11.0+cpu":
            raise RuntimeError(
                f"native oracle loaded unexpected torch: version={torch.__version__!r}, file={torch.__file__!r}"
            )
    values = np.asarray(actual.detach().cpu().numpy(), dtype=np.float32).reshape(-1).tolist()
    result = {
        "stage": args.stage,
        "enable_dft_loss": True,
        "implementation": implementation,
        "torch_version": torch.__version__,
        "torch_file": torch.__file__,
        "shape": list(actual.shape),
        "values": values,
    }

    if args.stage == "native":
        args.reference.write_text(json.dumps(result, sort_keys=True) + "\n")
    else:
        expected = json.loads(args.reference.read_text())
        if expected["stage"] != "native" or expected["enable_dft_loss"] is not True:
            raise RuntimeError("invalid native DFT oracle record")
        if result["shape"] != expected["shape"]:
            raise AssertionError(f"loss shape mismatch: {result['shape']} != {expected['shape']}")
        error = float(np.max(np.abs(np.asarray(values) - np.asarray(expected["values"]))))
        result["max_abs_error"] = error
        result["allclose"] = bool(np.allclose(values, expected["values"], rtol=1e-5, atol=1e-6))
        if not result["allclose"]:
            raise AssertionError(f"native/candidate DFT loss mismatch: max_abs_error={error}")
        args.reference.with_suffix(".candidate.json").write_text(json.dumps(result, sort_keys=True) + "\n")

    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
