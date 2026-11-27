from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

artifact, receipt = map(Path, sys.argv[1:])
config = json.loads((artifact / "config.json").read_text())
quant = config["quantization_config"]
assert quant["quant_method"] == "gptq" and quant["bits"] == 4
groups = Counter()
for shard in sorted(artifact.glob("*.safetensors")):
    with shard.open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
    for name, item in header.items():
        suffix = name.rsplit(".", 1)[-1]
        if suffix in {"qweight", "qzeros", "scales", "g_idx"}:
            assert name.startswith("thinker.model.layers.")
            if suffix != "scales":
                assert item["dtype"] == "I32", (name, item)
            groups[suffix] += 1
assert groups["qweight"] == groups["qzeros"] == groups["scales"] > 0, groups

weight_bytes = sum(shard.stat().st_size for shard in artifact.glob("*.safetensors"))
with torch.cuda.device(0):
    free, _ = torch.cuda.mem_get_info()
    assert free >= weight_bytes + 6 * 1024**3, (weight_bytes, free)
    torch.cuda.reset_peak_memory_stats()
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    artifact, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
).eval()
assert all(p.is_cuda and p.device.index == 0 for p in model.parameters())
if os.environ.get("OMNI_ROPE_INDEX_CPU") == "1":
    original_rope_index = model.thinker.get_rope_index

    def rope_index(input_ids, *args, **kwargs):
        device = input_ids.device
        def cpu(value):
            return value.cpu() if isinstance(value, torch.Tensor) else value
        with torch.device("cpu"):
            positions, deltas = original_rope_index(
                input_ids.cpu(), *(cpu(value) for value in args),
                **{name: cpu(value) for name, value in kwargs.items()},
            )
        return positions.to(device), deltas.to(device)

    model.thinker.get_rope_index = rope_index
processor = Qwen2_5OmniProcessor.from_pretrained(artifact, local_files_only=True)
image = Image.new("RGB", (112, 112), color=(221, 16, 24))
wave = (0.05 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
examples = [
    ("image", "Name the dominant color in the image.", {"images": [image]}),
    ("audio", "Describe what you hear.", {"audio": [wave], "sampling_rate": 16000}),
]
records, logits = [], []
for modality, question, media in examples:
    messages = [{"role": "user", "content": [{"type": modality}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], return_tensors="pt", **media).to("cuda:0")
    assert all(tensor.is_cuda for tensor in inputs.values())
    assert ("pixel_values" if modality == "image" else "input_features") in inputs
    with torch.inference_mode():
        result = model.thinker(**inputs, use_cache=False).logits[0, -1].float().cpu().numpy()
    assert result.size == config["thinker_config"]["text_config"]["vocab_size"]
    assert np.isfinite(result).all()
    logits.append(result)
    records.append(dict(modality=modality, input_ids=inputs["input_ids"].tolist(),
                        finite_logits=int(result.size)))
np.save(receipt / "logits.npy", np.stack(logits))
(receipt / "reload.json").write_text(json.dumps(dict(
    packed=groups, prompts=records, peak_reserved=torch.cuda.max_memory_reserved(0),
), indent=2))
