"""Run the pinned upstream example under native PyTorch and vLLM."""
import hashlib
import json
from pathlib import Path
import runpy
import sys

import torch
import vllm

from swift.infer_engine import VllmEngine

original = Path(sys.argv[1])
sha = hashlib.sha256(original.read_bytes()).hexdigest()
assert sha == "91a9cedc6c4c81e615e3ca38cfd3470d4c2712ca77c1bc0d15ca277a005f42a1"
assert torch.version.cuda and torch.cuda.is_available()
assert torch.cuda.device_count() == 1
assert "jittor" not in sys.modules and getattr(torch, "owner", None) is None
assert vllm.__version__ == "0.11.0"
print(json.dumps({
    "original_sha256": sha,
    "torch": torch.__version__,
    "torch_file": torch.__file__,
    "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(0),
    "vllm": vllm.__version__,
}), flush=True)

original_init = VllmEngine.__init__


def configure_engine(self, model_id_or_path, **kwargs):
    assert model_id_or_path == "Qwen/Qwen3-8B"
    assert kwargs == {"reasoning_parser": "qwen3", "gpu_memory_utilization": 0.9}
    original_init(
        self, model_id_or_path, max_model_len=16384, max_num_seqs=4,
        engine_kwargs={"max_num_batched_tokens": 2048}, **kwargs,
    )
    assert self.template.template_meta.is_thinking
    self.template.enable_thinking = True


VllmEngine.__init__ = configure_engine
runpy.run_path(str(original), run_name="__main__")
assert "jittor" not in sys.modules
