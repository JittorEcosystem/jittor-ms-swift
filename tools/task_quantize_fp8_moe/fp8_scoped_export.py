import json
from pathlib import Path
import runpy

from fp8_device_scope import quantize_on_target_device
from swift.arguments.base_args.quant_args import QuantizeArguments
from transformers import FineGrainedFP8Config

task = Path(__file__).resolve().parent
original = QuantizeArguments.get_quantization_config
exclusions = json.loads((task / "pytorch-fp8-exclusions.json").read_text())
assert set(exclusions) == {"lm_head", *(f"model.layers.{i}.mlp.gate" for i in range(48))}

def get_quantization_config(self):
    if self.quant_method == "fp8" and getattr(self, "model_type", None) == "qwen3_moe" and hasattr(self, "model_info"):
        return FineGrainedFP8Config(modules_to_not_convert=exclusions)
    return original(self)

QuantizeArguments.get_quantization_config = get_quantization_config
try:
    with quantize_on_target_device():
        runpy.run_path(str(task / "export_fp8.py"), run_name="__main__")
finally:
    QuantizeArguments.get_quantization_config = original
