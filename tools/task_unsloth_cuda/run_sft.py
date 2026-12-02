from pathlib import Path
import os
import runpy
import sys
import jittor as jt

assert Path(jt.__file__).resolve().is_relative_to(Path(os.environ["JITTOR_SOURCE_ROOT"]))
source, *arguments = sys.argv[1:]
sys.argv = [source, *arguments]
with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
    import torch
    assert torch.cuda.device_count() == 1 and "RTX 4090" in torch.cuda.get_device_name(0)
    from transformers.utils import import_utils

    # The official dense LoRA recipe does not use TorchAO quantization.
    import_utils._torchao_available = False
    if not hasattr(torch, "_disable_dynamo"):
        torch._disable_dynamo = torch._dynamo.disable
    helper = Path(__file__).with_name("checkpoint_helpers.py")
    scope = runpy.run_path(str(helper))
    scope["install"]()
    if not hasattr(torch.nn.Embedding, "from_pretrained"):
        def from_pretrained(cls, embeddings, freeze=True, padding_idx=None, max_norm=None,
                            norm_type=2.0, scale_grad_by_freq=False, sparse=False):
            if embeddings.ndim != 2:
                raise ValueError("Embedding weights must have two dimensions")
            layer = cls(*embeddings.shape, padding_idx=padding_idx, max_norm=max_norm,
                        norm_type=norm_type, scale_grad_by_freq=scale_grad_by_freq,
                        sparse=sparse, _weight=embeddings.detach(), _freeze=freeze,
                        device=embeddings.device, dtype=embeddings.dtype)
            layer.weight.requires_grad_(not freeze)
            return layer

        torch.nn.Embedding.from_pretrained = classmethod(from_pretrained)
        matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda", dtype=torch.bfloat16)
        probe = torch.nn.Embedding.from_pretrained(matrix)
        assert probe.weight.is_cuda and not probe.weight.requires_grad
        assert probe(torch.tensor([1], device="cuda")).tolist() == [[3.0, 4.0]]
    if not hasattr(torch.autograd, "_is_checkpoint_valid"):
        from contextvars import ContextVar
        from functools import wraps

        ordinary_backward = ContextVar("unsloth_ordinary_backward", default=False)
        tensor_backward = torch.Tensor.backward

        @wraps(tensor_backward)
        def backward(tensor, *args, **kwargs):
            allowed = len(args) < 4 and kwargs.get("inputs") is None
            token = ordinary_backward.set(allowed)
            try:
                return tensor_backward(tensor, *args, **kwargs)
            finally:
                ordinary_backward.reset(token)

        torch.Tensor.backward = backward
        torch.autograd._is_checkpoint_valid = ordinary_backward.get
    from torch.utils import checkpoint as torch_checkpoint
    original_checkpoint = torch_checkpoint.checkpoint
    import unsloth
    from unsloth_zoo import gradient_checkpointing as zoo_checkpoint

    def unsloth_checkpoint(function, *inputs, use_reentrant=None,
                           context_fn=zoo_checkpoint.noop_context_fn,
                           determinism_check="default", debug=False, **kwargs):
        if context_fn is not zoo_checkpoint.noop_context_fn or debug or determinism_check != "default":
            raise NotImplementedError("Jittor checkpoint replay requires the default context")
        return original_checkpoint(function, *inputs, use_reentrant=True, **kwargs)

    zoo_checkpoint.unsloth_checkpoint = unsloth_checkpoint
    from swift.tuners.base import Swift
    runpy.run_path(source, run_name="__main__")
assert int(jt.core.backend_fallback_count()) == 0
print("UNSLOTH_JITTOR_ZERO_FALLBACK", flush=True)
