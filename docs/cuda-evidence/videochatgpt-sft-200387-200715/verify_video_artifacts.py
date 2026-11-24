"""Verify the original VideoChatGPT Swift SFT artifacts and full-run outcome."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

OFFICIAL = {
    "model": "Qwen/Qwen2.5-VL-7B-Instruct",
    "dataset": ["swift/VideoChatGPT:all"],
    "num_train_epochs": 1,
    "gradient_accumulation_steps": 8,
    "per_device_train_batch_size": 1,
    "split_dataset_ratio": 0.01,
    "torch_dtype": "bfloat16",
    "tuner_type": "lora",
    "lora_rank": 8,
    "eval_steps": 50,
    "save_steps": 50,
    "max_length": 2048,
    "max_steps": -1,
}


def read_json(path):
    return json.loads(path.read_text())


def validate_checkpoint(checkpoint):
    state = read_json(checkpoint / "trainer_state.json")
    step = state["global_step"]
    assert state["max_steps"] == 199 and 0 < step <= 199
    args = read_json(checkpoint / "args.json")
    for key, expected in OFFICIAL.items():
        assert args[key] == expected, (key, args[key], expected)
    assert args["deepspeed"]["zero_optimization"]["stage"] == 2
    lora = read_json(checkpoint / "adapter_config.json")
    assert lora["peft_type"] == "LORA" and lora["r"] == 8
    adapter = checkpoint / "adapter_model.safetensors"
    with adapter.open("rb") as weights:
        size, = struct.unpack("<Q", weights.read(8))
        assert 0 < size <= 16 * 1024 * 1024
        records = json.loads(weights.read(size))
        data_size = adapter.stat().st_size - 8 - size
    tensors = {name: entry for name, entry in records.items() if name != "__metadata__"}
    assert tensors and all("lora_" in name for name in tensors)
    ordered = sorted(entry["data_offsets"] for entry in tensors.values())
    assert ordered[0][0] == 0 and ordered[-1][1] == data_size
    assert all(lo < hi for lo, hi in ordered)
    assert all(before[1] == after[0] for before, after in zip(ordered, ordered[1:]))
    for rank in (0, 1):
        assert (checkpoint / f"rng_state_{rank}.pth").stat().st_size > 0
        assert (checkpoint / f"global_step{step}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").stat().st_size > 0
    assert (checkpoint / "scheduler.pt").stat().st_size > 0
    assert (checkpoint / f"global_step{step}/mp_rank_00_model_states.pt").stat().st_size > 0
    metrics = state["log_history"]
    for entry in metrics:
        for name in ("loss", "eval_loss", "grad_norm", "train_loss"):
            if name in entry:
                assert math.isfinite(entry[name]), entry
    return state, len(tensors), hashlib.sha256(adapter.read_bytes()).hexdigest()


def validate_run(out, prior=None):
    fields = dict(line.split("=", 1) for line in (out / "exit.txt").read_text().splitlines())
    assert fields["exit"] == "0" and fields["step"] == "0" and fields["allocated_gpus"] == "2"
    final, = (out / "output").glob("v*/checkpoint-199")
    state, tensors, sha = validate_checkpoint(final)
    assert state["global_step"] == state["max_steps"] == 199
    assert 0.98 <= state["epoch"] <= 1.01
    original = out if prior is None else prior
    checkpoint_receipts = {}
    for step in (50, 100, 150):
        saved_state, _, saved_sha = validate_checkpoint(original / f"resume-checkpoint-{step}")
        assert saved_state["global_step"] == step
        assert any(entry["step"] == step and "eval_loss" in entry for entry in saved_state["log_history"])
        assert state["log_history"][:len(saved_state["log_history"])] == saved_state["log_history"]
        checkpoint_receipts[step] = saved_sha
    final_eval, = [row for row in state["log_history"]
                   if row["step"] == 199 and "eval_loss" in row]
    evidence = {"step_id": fields["job"] + ".0", "node": fields["node"], "gpus": 2,
                "global_step": 199, "epoch": state["epoch"], "adapter_tensors": tensors,
                "adapter_sha256": sha, "eval_loss": final_eval["eval_loss"]}
    if prior is not None:
        args = read_json(final / "args.json")
        assert Path(args["resume_from_checkpoint"]).name == "resume-checkpoint"
        verified = (out / "resume-proof.log").read_text().splitlines()
        assert len(verified) == 16 and all(line.endswith(": OK") for line in verified)
        assert sha != checkpoint_receipts[150]
        assert any(150 < row["step"] < 199 and "loss" in row for row in state["log_history"])
        evidence["resumed_from_step"] = 150
    return evidence


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if len(sys.argv) == 3 and sys.argv[2].isdigit():
        state, tensors, sha = validate_checkpoint(out)
        assert state["global_step"] == int(sys.argv[2])
        print(json.dumps({"step": state["global_step"], "adapter_tensors": tensors, "adapter_sha256": sha}))
    else:
        prior = Path(sys.argv[2]) if len(sys.argv) == 3 else None
        print(json.dumps(validate_run(out, prior)))
