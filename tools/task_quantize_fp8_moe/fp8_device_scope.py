from contextlib import contextmanager
from functools import wraps

import torch
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

@contextmanager
def quantize_on_target_device():
    original = FineGrainedFP8HfQuantizer.create_quantized_param

    @wraps(original)
    def create_quantized_param(self, model, param_value, param_name, target_device, *args, **kwargs):
        with torch.cuda.device(target_device):
            return original(self, model, param_value, param_name, target_device, *args, **kwargs)

    FineGrainedFP8HfQuantizer.create_quantized_param = create_quantized_param
    try:
        yield
    finally:
        FineGrainedFP8HfQuantizer.create_quantized_param = original
