"""Compare the paired one-epoch Hunyuan-OCR CUDA training receipts."""

import argparse
import json
import math
from pathlib import Path

STEPS = 1250
EVAL_STEPS = list(range(50, STEPS + 1, 50))


def read(path):
    return json.loads(path.read_text())


def metrics(state, completed_steps):
    assert state["global_step"] == completed_steps
    assert state["max_steps"] == STEPS
    assert state["train_batch_size"] == 4 and state["num_train_epochs"] == 1
    assert state["eval_steps"] == state["save_steps"] == 50
    assert state["logging_steps"] == 5
    if completed_steps == STEPS:
        assert math.isclose(state["epoch"], 1.0)
    evaluation = {}
    training = {}
    for row in state["log_history"]:
        if "eval_loss" in row:
            loss, accuracy = row["eval_loss"], row["eval_token_acc"]
            assert math.isfinite(loss) and 0 <= accuracy <= 1
            evaluation[row["step"]] = {"loss": loss, "token_accuracy": accuracy}
        if "loss" in row and "grad_norm" in row:
            loss, norm = row["loss"], row["grad_norm"]
            assert math.isfinite(loss) and math.isfinite(norm) and norm > 0
            training[row["step"]] = {"loss": loss, "grad_norm": norm}
    assert sorted(evaluation) == [step for step in EVAL_STEPS if step <= completed_steps]
    assert sorted(training) == [1, *range(5, completed_steps + 1, 5)]
    return training, evaluation


def compare(native, candidate, runtime):
    native_training, native_eval = metrics(native, STEPS)
    candidate_training, candidate_eval = metrics(candidate, STEPS)
    assert native_training.keys() == candidate_training.keys()
    assert runtime["device"].endswith("RTX 4090")
    assert runtime["fallback_count"] == 0 and runtime["updates"] == STEPS
    assert math.isclose(runtime["epoch"], 1.0)
    parameters = {row["parameter"]: row["l2_delta"] for row in runtime["parameters"]}
    assert len(parameters) == len(runtime["parameters"]) == 336
    assert all(math.isfinite(delta) and delta > 0 for delta in parameters.values())
    return {
        "completed_steps": STEPS,
        "fallback_count": runtime["fallback_count"],
        "changed_lora_parameters": len(parameters),
        "training": [
            {"step": step, "pytorch": native_training[step], "jittor": candidate_training[step]}
            for step in sorted(native_training)
        ],
        "evaluation": [
            {"step": step, "pytorch": native_eval[step], "jittor": candidate_eval[step]}
            for step in EVAL_STEPS
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pytorch", type=Path)
    parser.add_argument("jittor", type=Path)
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.pytorch), read(args.jittor), read(args.runtime)),
                     indent=2, allow_nan=False))
