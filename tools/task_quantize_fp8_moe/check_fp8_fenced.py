from collections import Counter
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

artifact, receipt = map(Path, sys.argv[1:])
config = json.loads((artifact / "config.json").read_text())
quant = config["quantization_config"]
assert quant["quant_method"] == "fp8" and quant["weight_block_size"] == [128, 128]
packed = Counter()
for shard in sorted(artifact.glob("*.safetensors")):
    with shard.open("rb") as stream:
        header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if info["dtype"] == "F8_E4M3":
            packed["all_fp8"] += 1
            packed["experts_fp8"] += ".mlp.experts." in key
        if key.endswith(".weight_scale_inv"):
            packed["scales"] += 1
assert dict(packed) == dict(all_fp8=18624, experts_fp8=18432, scales=18624), packed
device_map = json.loads((receipt / "device_map.json").read_text())
assert torch.cuda.device_count() == 2
for device in range(2):
    with torch.cuda.device(device):
        torch.cuda.mem_get_info()
        torch.cuda.reset_peak_memory_stats()
if os.environ.get("FP8_CUDNN_SDPA") == "1":
    torch.backends.cuda.enable_cudnn_sdp(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
model = AutoModelForCausalLM.from_pretrained(
    artifact, local_files_only=True, device_map=device_map, torch_dtype=torch.bfloat16,
).eval()
assert {str(parameter.device) for parameter in model.parameters()} == {"cuda:0", "cuda:1"}
for name, parameter in model.named_parameters():
    owner = next(prefix for prefix in device_map if name.startswith(prefix + "."))
    assert parameter.device.index == device_map[owner], (name, parameter.device)
if os.environ.get("FP8_FENCE_EXPERTS") == "1":
    import jittor as jt
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeMLP

    def sync_expert(module, inputs, output):
        with torch.cuda.device(inputs[0].device):
            jt.sync([inputs[0], output], device_sync=True, weak_sync=False)

    expert_count = 0
    for module in model.modules():
        if isinstance(module, Qwen3MoeMLP):
            expert_count += 1
            module.register_forward_hook(sync_expert)
            for name in ("gate_proj", "up_proj", "act_fn", "down_proj"):
                getattr(module, name).register_forward_hook(sync_expert)
    assert expert_count == 6144, expert_count

tokenizer = AutoTokenizer.from_pretrained(artifact, local_files_only=True)
prompts = ["Name one planet and one of its moons.", "用一句话解释孔雀为什么会开屏。"]
outputs = []
token_ids = []
with torch.inference_mode():
    for query in prompts:
        text = tokenizer.apply_chat_template([{"role": "user", "content": query}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        batch = tokenizer(text, return_tensors="pt").to("cuda:0")
        token_ids.append(batch["input_ids"].tolist())
        outputs.append(model(**batch, use_cache=False).logits[0, -1].float().cpu().numpy())
logits = np.stack(outputs)
assert logits.shape == (2, config["vocab_size"]) and np.isfinite(logits).all()
np.save(receipt / "logits.npy", logits)
(receipt / "reload.json").write_text(json.dumps(dict(
    packed=packed, input_ids=token_ids, finite_logits=int(logits.size),
    peak_reserved=[torch.cuda.max_memory_reserved(i) for i in range(2)],
), indent=2))
