"""Capture the exact two microbatches and parameters when ZeRO-2 diverges."""

from collections import deque
from functools import wraps
import json
import math
import os
from pathlib import Path


def install():
    import torch
    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
    from safetensors.numpy import save_file
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    forward = Qwen3VLForConditionalGeneration.forward
    norm = DeepSpeedZeroOptimizer.scaled_global_norm
    rank = int(os.environ["RANK"])
    recent = deque(maxlen=2)
    seen_steps = 0

    def to_numpy(t):
        item = t.detach()
        if str(item.dtype) == "torch.bfloat16":
            item = item.float()
        return item.cpu().numpy()

    @wraps(forward)
    def remember(model, *args, **kwargs):
        output = forward(model, *args, **kwargs)
        if model.training and "labels" in kwargs and kwargs["labels"] is not None:
            recent.append((model, kwargs, output.loss.detach()))
        return output

    @wraps(norm)
    def check(optimizer, *args, **kwargs):
        nonlocal seen_steps
        result = norm(optimizer, *args, **kwargs)
        seen_steps += 1
        if seen_steps < 10:
            return result
        number = float(result.item())
        if rank == 0:
            print("MIXED_ZERO2_STEP_NORM", seen_steps, number, flush=True)
        if math.isfinite(number) and number <= 8:
            return result

        run = Path(os.environ["RUN_ROOT"]) / f"spike-step{seen_steps}-rank{rank}"
        run.mkdir(exist_ok=False)
        with torch.no_grad():
            model = recent[-1][0]
            trainable = {n: to_numpy(p) for n, p in model.named_parameters() if p.requires_grad}
            save_file(trainable, run / "trainable.safetensors")
            logs = []
            for i, (_, batch, loss) in enumerate(recent):
                tensors = {k: to_numpy(t) for k, t in batch.items() if torch.is_tensor(t)}
                save_file(tensors, run / f"microbatch-{i}.safetensors")
                metadata = {k: v for k, v in batch.items() if isinstance(v, (str, bool, float, int))}
                (run / f"microbatch-{i}.json").write_text(json.dumps({"kwargs": metadata}))
                logs.append(float(loss.item()))
            partition_gradients = {
                f"{group}.{i}": to_numpy(grad)
                for group, grads in optimizer.averaged_gradients.items()
                for i, grad in enumerate(grads) if grad is not None
            }
            save_file(partition_gradients, run / "reduced-gradients.safetensors")
            (run / "complete.json").write_text(json.dumps({"norm": number, "microbatch_losses": logs}))
        print("MIXED_ZERO2_SPIKE", seen_steps, rank, number, logs, str(run), flush=True)
        raise RuntimeError(f"Captured divergent ZeRO-2 update {seen_steps} on rank {rank}")

    Qwen3VLForConditionalGeneration.forward = remember
    DeepSpeedZeroOptimizer.scaled_global_norm = check
