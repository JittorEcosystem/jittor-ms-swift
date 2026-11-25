"""Run the original MS-Swift recipe with the versioned CUDA adapter."""
import json
from pathlib import Path
import sys

import torch
from jittor_adapters.vllm.observed import activate

graph_file, original, out = map(Path, sys.argv[1:])
total, captures = activate(graph_file, out)

import runpy
from swift.infer_engine import VllmEngine

engine_init = VllmEngine.__init__


def configure_engine(self, model_id_or_path, **kwargs):
    assert model_id_or_path == "Qwen/Qwen3-8B"
    assert kwargs["reasoning_parser"] == "qwen3"
    assert kwargs["gpu_memory_utilization"] == 0.9
    assert not kwargs.get("enforce_eager")
    assert kwargs.get("max_model_len") is None and kwargs.get("engine_kwargs") is None
    kwargs["max_model_len"] = 16384
    kwargs["engine_kwargs"] = {"max_num_batched_tokens": 2048}
    kwargs["max_num_seqs"] = 4
    engine_init(self, model_id_or_path, **kwargs)
    assert self.template.template_meta.is_thinking
    assert self.template.template_meta.non_thinking_prefix == "<think>\n\n</think>\n\n"
    # Choosing the Qwen3 reasoning parser opts the automatically selected mixed
    # template into thinking. Its default prefix explicitly disables thinking.
    self.template.enable_thinking = True
    assert not self.template._get_response_prefix().startswith("<think>\n\n</think>")


VllmEngine.__init__ = configure_engine
runpy.run_path(str(original), run_name="__main__")
assert total["decode_attention"] >= 72
assert captures.replays > 0 and captures.refusals == 0
assert torch.owner.core.backend_fallback_count() == 0
(out/"compiled-parser-worker.json").write_text(json.dumps({
    **total, "region_cuda_graph_replays": captures.replays,
    "backend_fallback_count": torch.owner.core.backend_fallback_count(),
    "original_sha256": "91a9cedc6c4c81e615e3ca38cfd3470d4c2712ca77c1bc0d15ca277a005f42a1",
    "max_model_len": 16384, "max_num_batched_tokens": 2048,
}, indent=2)+"\n")
