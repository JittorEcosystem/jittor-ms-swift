"""Locate the first nonfinite value across ZeRO-2 backward and AdamW."""

from functools import wraps
import os


def install():
    import torch
    from deepspeed.runtime.engine import DeepSpeedEngine
    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

    rank = os.environ["RANK"]
    backward = DeepSpeedEngine.backward
    group_step = DeepSpeedZeroOptimizer._optimizer_step
    compute_norm = DeepSpeedZeroOptimizer.scaled_global_norm
    count = 0
    updates = 0

    def report(stage, t):
        with torch.no_grad():
            value = torch.max(t.detach().abs()).item()
        print("MIXED_ZERO2_FINITE", rank, stage, list(t.shape), str(t.dtype),
              str(t.device), value, flush=True)
        return value

    def require_finite(stage, tensor):
        import math

        limit = report(stage, tensor)
        if not math.isfinite(limit):
            raise RuntimeError(f"First nonfinite ZeRO-2 value at {stage}, rank {rank}")

    @wraps(backward)
    def inspected_backward(engine, loss, *args, **kwargs):
        nonlocal count
        count += 1
        if count <= 8:
            require_finite(f"loss-microbatch-{count}", loss)
        return backward(engine, loss, *args, **kwargs)

    @wraps(compute_norm)
    def inspected_norm(optimizer, *args, **kwargs):
        if updates < 2:
            for group, grads in optimizer.averaged_gradients.items():
                samples = [t.detach().abs().amax() for t in grads if t is not None and t.numel()]
                if samples:
                    print("MIXED_ZERO2_GROUP", rank, group, len(samples), flush=True)
                    require_finite(f"reduced-gradients:{group}", torch.stack(samples))
        result = compute_norm(optimizer, *args, **kwargs)
        if updates < 2:
            require_finite("norm", result)
        return result

    @wraps(group_step)
    def inspected_group_step(optimizer, group, *args, **kwargs):
        nonlocal updates
        updates += 1
        monitor = updates <= 4
        param = optimizer.single_partition_of_fp32_groups[group]
        if monitor:
            require_finite("optimizer-weight-before", param)
            if param.grad is not None:
                require_finite("optimizer-gradient", param.grad)
        result = group_step(optimizer, group, *args, **kwargs)
        if monitor:
            require_finite("optimizer-weight-after", param)
            state = optimizer.optimizer.state.get(param, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key in state:
                    require_finite(f"optimizer-{key}", state[key])
        return result

    DeepSpeedEngine.backward = inspected_backward
    DeepSpeedZeroOptimizer.scaled_global_norm = inspected_norm
    DeepSpeedZeroOptimizer._optimizer_step = inspected_group_step
