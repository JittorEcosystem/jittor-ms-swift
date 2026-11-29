"""Give DeepSpeed ownership of the LM head read by Liger's fused loss."""
from functools import wraps
from hashlib import sha256
from pathlib import Path


def make_forward(forward, register, unavailable):
    @wraps(forward)
    def with_external_weight(model, *args, **kwargs):
        weight = model.lm_head.weight
        if getattr(weight, "ds_status", None) == unavailable:
            register(model, weight)
            weight.all_gather()
            if weight.numel() == 0:
                raise RuntimeError("ZeRO-3 left the Liger LM head partitioned after all_gather")
        return forward(model, *args, **kwargs)

    return with_external_weight


def install():
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus, register_external_parameter
    from liger_kernel.transformers.model import qwen3_vl_moe

    digest = sha256(Path(qwen3_vl_moe.__file__).read_bytes()).hexdigest()
    if digest != "08910573006a22d484c3d340d26844a339434e022e250e954e382487988b67bf":
        raise RuntimeError("Unexpected Liger Qwen3-VL-MoE source")
    qwen3_vl_moe.lce_forward = make_forward(
        qwen3_vl_moe.lce_forward, register_external_parameter, ZeroParamStatus.NOT_AVAILABLE)
