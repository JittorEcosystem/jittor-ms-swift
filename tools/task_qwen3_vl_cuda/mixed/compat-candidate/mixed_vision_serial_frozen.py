"""Preserve Torch no-grad behavior for the frozen Qwen3-VL vision call."""
from functools import wraps


def install():
    import jittor as jt
    import torch
    from jittor._core.flags import _output_requires_grad
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    forward = Qwen3VLVisionModel.forward
    first = True

    def sample(stage, grad):
        print("MIXED_VISION_MEMORY", stage, "grad", grad, "allocated",
              torch.cuda.memory_allocated(), "reserved", torch.cuda.memory_reserved(),
              "peak", torch.cuda.max_memory_allocated(), flush=True)

    def output_hook(layer):
        def log(module, args, output):
            sample(layer, bool(output.requires_grad))
        return log

    def run(module, *args, **kwargs):
        parameters = tuple(module.parameters())
        buffers = tuple(module.buffers())
        if _output_requires_grad(args, kwargs, parameters, buffers):
            return forward(module, *args, **kwargs)
        # Keep the frozen branch on the calling thread so an inference
        # submission cannot overlap training-owned tensor storage.
        with torch.no_grad(), jt.flag_scope(async_execution=0):
            features, deepstack = forward(module, *args, **kwargs)
            for item in (features, *deepstack):
                item.sync()
            return features, deepstack

    @wraps(forward)
    def traced(module, *args, **kwargs):
        nonlocal first
        if not first:
            return run(module, *args, **kwargs)
        first = False
        pixel = args[0] if args else kwargs["hidden_states"]
        print("MIXED_VISION_INPUT", tuple(pixel.shape), "input_grad", pixel.requires_grad,
              "parameters_grad", sum(p.requires_grad for p in module.parameters()), flush=True)
        sample("before", pixel.requires_grad)
        handles = [block.register_forward_hook(output_hook(i))
                   for i, block in enumerate(module.blocks)]
        try:
            return run(module, *args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()

    Qwen3VLVisionModel.forward = traced
