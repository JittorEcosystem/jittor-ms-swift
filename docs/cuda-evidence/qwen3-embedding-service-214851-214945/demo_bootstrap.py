"""Expose the pinned pure-Python FX pytree implementation to Jittor Torch."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType

import torch
import torch.fx
from torch.utils import _pytree

def _singleton_monitored_barrier(group=None, timeout=None, wait_all_ranks=False):
    dist = torch.distributed
    if dist.get_world_size(group) != 1:
        raise RuntimeError("SGLang monitored_barrier requires a timed multi-rank implementation")
    return dist.barrier(group=group)

def activate():
    from torch import _utils as torch_utils

    if not hasattr(torch_utils, "_element_size"):
        torch_utils._element_size = lambda dtype: torch.empty((), dtype=dtype, device="cpu").element_size()
    assert torch_utils._element_size(torch.bfloat16) == 2
    if not hasattr(torch.distributed, "monitored_barrier"):
        torch.distributed.monitored_barrier = _singleton_monitored_barrier
    from transformers import utils as hf_utils
    from transformers.utils import import_utils
    # The dense official model does not use torchao. Its installed wheel
    # requires PyTorch sparse Triton internals unavailable to this shim.
    import_utils._torchao_available = False
    # Swift loads the Transformers registry for metadata; SGLang owns
    # attention. The shim has no flash_attn.layers.rotary package.
    import_utils.is_flash_attn_2_available = lambda: False
    hf_utils.is_flash_attn_2_available = import_utils.is_flash_attn_2_available
    if not hasattr(torch, "_jit_internal"):
        jit_internal = ModuleType("torch._jit_internal")
        jit_internal.is_scripting = torch.jit.is_scripting
        torch._jit_internal = jit_internal
        sys.modules[jit_internal.__name__] = jit_internal
    assert not torch._jit_internal.is_scripting()
    if hasattr(torch.fx, "_pytree"):
        return
    if not hasattr(_pytree.TreeSpec, "is_leaf"):
        _pytree.TreeSpec.is_leaf = lambda self: self.type is None
    if not hasattr(_pytree.LeafSpec, "is_leaf"):
        _pytree.LeafSpec.is_leaf = lambda self: True
    if not hasattr(_pytree.TreeSpec, "num_children"):
        _pytree.TreeSpec.num_children = property(lambda self: len(self.children_specs))
    path = Path(os.environ["SGLANG_PYTORCH_FX_PYTREE"])
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == "de7c0315fb7a2417a11c06ab5dbfd734260b0a51111fb2147a708d9b9861fa18"
    swap = "for return_type in torch.return_types.all_return_types:"
    source = data.decode().replace("import torch.return_types\n", "import torch\n").replace(swap,
        'for return_type in getattr(getattr(torch, "return_types", None), "all_return_types", ()):')
    assert source != data.decode()
    spec = importlib.util.spec_from_file_location("torch.fx._pytree", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    torch.fx._pytree = module
    example = {"key": [1, (2, 3)]}
    leaves, shape = _pytree.tree_flatten(example)
    assert module.tree_flatten_spec(example, shape, exact_structural_match=True) == leaves

def _register_dense_sglang():
    from sglang.srt.model_executor import model_runner
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.rotary_embedding import RotaryEmbedding

    # Use SGLang tensor implementations for operations registered only with
    # the native PyTorch CUDA dispatcher by the compiled extension.
    RMSNorm.forward_cuda = RMSNorm.forward_native
    SiluAndMul.forward_cuda = SiluAndMul.forward_native
    RotaryEmbedding.forward_cuda = RotaryEmbedding.forward_native
    apply_quantization = model_runner.apply_torchao_config_to_model

    def apply_only_when_configured(model, config, *args, **kwargs):
        if config is None or config == "":
            return model
        return apply_quantization(model, config, *args, **kwargs)

    model_runner.apply_torchao_config_to_model = apply_only_when_configured

    from sglang.srt.models.qwen3 import Qwen3ForCausalLM

    load_qwen3_weights = Qwen3ForCausalLM.load_weights

    def load_embedding_weights(model, weights):
        def canonical_names():
            for name, weight in weights:
                # Qwen3Model checkpoints omit the causal wrapper's prefix.
                if name.startswith(("embed_tokens.", "layers.", "norm.")):
                    name = "model." + name
                yield name, weight
        return load_qwen3_weights(model, canonical_names())

    Qwen3ForCausalLM.load_weights = load_embedding_weights

    from swift.infer_engine.sglang_engine import SglangEngine

    prepare_server_args = SglangEngine._prepare_server_args

    def prepare_jittor_server_args(engine, engine_kwargs):
        kwargs = dict(engine_kwargs or {})
        kwargs.setdefault("attention_backend", "torch_native")
        kwargs.setdefault("sampling_backend", "pytorch")
        kwargs.setdefault("disable_overlap_schedule", True)
        engine.log_level = "info"
        return prepare_server_args(engine, kwargs)

    SglangEngine._prepare_server_args = prepare_jittor_server_args

if __name__ in ("__main__", "__mp_main__"):
    activate()
    _register_dense_sglang()

def register_embedding_batch():
    from dataclasses import dataclass, replace
    from fastapi import Request
    from swift.infer_engine.protocol import EmbeddingRequest, EmbeddingResponse
    from swift.pipelines.infer.deploy import SwiftDeploy

    @dataclass
    class BatchEmbeddingRequest(EmbeddingRequest):
        input: str | list[str]

    single = SwiftDeploy.create_embedding

    async def embeddings(self, request: BatchEmbeddingRequest, raw_request: Request):
        if isinstance(request.input, str):
            return await single(self, request, raw_request)
        if not request.input:
            from http import HTTPStatus
            return self.create_error_response(HTTPStatus.BAD_REQUEST, "input cannot be empty")
        responses = []
        for text in request.input:
            response = await single(self, replace(request, input=text), raw_request)
            if not isinstance(response, EmbeddingResponse):
                return response
            responses.append(response)
        first = responses[0]
        usage = replace(first.usage,
                        prompt_tokens=sum(x.usage.prompt_tokens for x in responses),
                        completion_tokens=sum(x.usage.completion_tokens for x in responses),
                        total_tokens=sum(x.usage.total_tokens for x in responses))
        return replace(first, data=[replace(x.data[0], index=i)
                                   for i, x in enumerate(responses)], usage=usage)

    SwiftDeploy.create_embedding = embeddings


if __name__ == "__main__":
    assert sys.argv[1] == "deploy"
    register_embedding_batch()
    from swift.pipelines import deploy_main
    deploy_main(sys.argv[2:])
