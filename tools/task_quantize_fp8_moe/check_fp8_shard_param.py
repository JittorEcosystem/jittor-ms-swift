import sys

import numpy as np
import torch
from transformers import FineGrainedFP8Config
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer
from fp8_device_scope import quantize_on_target_device

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Module()
        self.proj.register_buffer("weight", torch.empty((768, 2048), device="meta", dtype=torch.float8_e4m3fn))
        self.proj.register_buffer("weight_scale_inv", torch.empty((6, 16), device="meta", dtype=torch.float32))

rng = np.random.default_rng(426)
weight = torch.tensor(rng.standard_normal((768, 2048), dtype=np.float32), dtype=torch.bfloat16, device="cpu")
quantizer = FineGrainedFP8HfQuantizer(FineGrainedFP8Config())
results = {}
with quantize_on_target_device():
    for index in (0, 1, 0, 1):
        torch.cuda.set_device(1 - index)
        model = Model()
        quantizer.create_quantized_param(model, weight, "proj.weight", index, {})
        assert torch.cuda.current_device() == 1 - index
        for name, tensor in model.proj.named_buffers():
            assert tensor.device.index == index and tensor.is_cuda, (name, tensor.device)
            key = f"cuda{index}_{name}"
            values = tensor.float().cpu().numpy()
            assert np.isfinite(values).all()
            if key in results:
                np.testing.assert_array_equal(values, results[key])
            results[key] = values
np.savez(sys.argv[1], **results)
if len(sys.argv) == 3:
    with np.load(sys.argv[2]) as native:
        assert set(native.files) == set(results)
        for name, data in results.items():
            np.testing.assert_array_equal(data, native[name])
