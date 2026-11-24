"""Validate a captured single-GPU official multimodal LoRA checkpoint."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

STEPS = {"audio": 1241, "caption": 1245, "grounding": 1238, "ocr": 1250}


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_report(contract, checkpoint, expected_step):
    task = Path(contract["official_path"]).stem
    total = STEPS[task]
    assert contract["official_path"] == f"examples/train/multimodal/{task}.sh"
    assert contract["official_gpu_count"] == 1
    args = load(checkpoint / "args.json")
    cadence, length = (50, 4096) if task == "ocr" else (100, 2048)
    expected_args = {
        "model": contract["model"],
        "dataset": [contract["dataset"]],
        "tuner_type": "lora",
        "torch_dtype": "bfloat16",
        "num_train_epochs": 1,
        "max_steps": -1,
        "gradient_accumulation_steps": 16,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "lora_rank": 8,
        "learning_rate": 1e-4,
        "split_dataset_ratio": 0.01,
        "eval_steps": cadence,
        "save_steps": cadence,
        "max_length": length,
        "deepspeed": None,
    }
    for key, expected in expected_args.items():
        assert args[key] == expected, (key, args[key], expected)
    state = load(checkpoint / "trainer_state.json")
    assert (state["global_step"], state["max_steps"]) == (expected_step, total)
    assert all(math.isfinite(row[metric]) for row in state["log_history"]
               for metric in ("loss", "eval_loss", "grad_norm") if metric in row)
    final_eval, = [row["eval_loss"] for row in state["log_history"]
                   if row["step"] == expected_step and "eval_loss" in row]
    if expected_step == total:
        assert 0.98 <= state["epoch"] <= 1.01
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        assert (checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0, name
    config = load(checkpoint / "adapter_config.json")
    assert (config["peft_type"], config["r"]) == ("LORA", 8)
    weights = checkpoint / "adapter_model.safetensors"
    with weights.open("rb") as f:
        header_size, = struct.unpack("<Q", f.read(8))
        assert 0 < header_size < (16 << 20)
        header = json.loads(f.read(header_size))
    tensors = {name: spec for name, spec in header.items() if name != "__metadata__"}
    assert tensors and all("lora_" in name for name in tensors)
    offsets = sorted(spec["data_offsets"] for spec in tensors.values())
    assert offsets[0][0] == 0 and offsets[-1][1] == weights.stat().st_size - 8 - header_size
    assert all(lo < hi for lo, hi in offsets)
    assert all(a[1] == b[0] for a, b in zip(offsets, offsets[1:]))
    return {"task": task, "step": expected_step, "max_steps": total,
            "eval_loss": final_eval, "lora_tensors": len(tensors),
            "adapter_sha256": sha256(weights)}


def main(contract_path, checkpoint_or_result, step=None):
    contract = load(contract_path)
    if step is not None:
        return checkpoint_report(contract, checkpoint_or_result, step)
    result = checkpoint_or_result
    task = Path(contract["official_path"]).stem
    fields = dict(line.split("=", 1) for line in (result / "exit.txt").read_text().splitlines())
    assert fields["exit"] == "0" and fields["step"] == "0" and fields["allocated_gpus"] == "1"
    final, = (result / "output").glob(f"v*/checkpoint-{STEPS[task]}")
    report = checkpoint_report(contract, final, STEPS[task])
    report.update(step_id=fields["job"] + ".0", node=fields["node"], gpus=1)
    return report


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2]),
                          int(sys.argv[3]) if len(sys.argv) == 4 else None)))
