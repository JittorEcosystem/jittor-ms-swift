"""Explicit AutoAWQ GEMM backend implemented by Jittor CPU ops.

This module is only for the independent Candidate runtime. It never imports
Intel Extension for PyTorch and never changes package/version metadata.
"""
from __future__ import annotations

_INSTALLED = False
_ORIGINAL_VALIDATE = None
_ORIGINAL_GEMM = None


def _candidate_cpu_namespace():
    import sys
    torch = sys.modules.get("torch")
    if torch is None or type(torch).__name__ != "TorchNamespace":
        return False
    import jittor as jt
    if not issubclass(torch.Tensor, jt.Var):
        return False
    if bool(getattr(jt.flags, "use_cuda", False)):
        return False
    if bool(getattr(jt.flags, "use_acl", False)):
        return False
    return True


def install_awq_jittor_cpu():
    """Install the explicit AWQ GEMM route in a real Jittor CPU runtime."""
    global _INSTALLED, _ORIGINAL_VALIDATE, _ORIGINAL_GEMM
    if _INSTALLED:
        return {"backend": "autoawq-gemm-jittor-cpu", "installed": True}
    if not _candidate_cpu_namespace():
        return {"backend": None, "installed": False}

    import jittor as jt
    import torch
    import awq.modules.linear.gemm as awq_gemm
    import awq.utils.packing_utils as awq_packing
    import peft.tuners.lora.awq as peft_awq
    import transformers.integrations.awq as hf_awq
    import transformers.quantizers.quantizer_awq as quantizer_awq
    from transformers.utils.quantization_config import AWQLinearVersion
    dequantize_gemm = awq_packing.dequantize_gemm

    # Refuse a mixed process in which any AWQ participant captured Native
    # PyTorch before Candidate shim activation; do not let it load numeric DSOs.
    participants = {
        "Core torch namespace": torch,
        "AutoAWQ GEMM": awq_gemm.__dict__.get("torch"),
        "AutoAWQ packing": awq_packing.__dict__.get("torch"),
        "Transformers AWQ integration": hf_awq.__dict__.get("torch"),
        "Transformers AWQ quantizer": quantizer_awq.__dict__.get("torch"),
        "PEFT AWQ dispatch": peft_awq.__dict__.get("torch"),
    }
    for label, namespace in participants.items():
        if namespace is None or not issubclass(namespace.Tensor, jt.Var):
            raise RuntimeError(f"{label} did not capture the Candidate Jittor torch namespace")

    _ORIGINAL_GEMM = awq_gemm.WQLinear_GEMM
    _ORIGINAL_VALIDATE = quantizer_awq.AwqQuantizer.validate_environment
    base_cls = _ORIGINAL_GEMM

    def _require_cpu_device_map(device_map):
        if device_map is None:
            raise RuntimeError("AWQ Jittor CPU backend requires device_map='cpu' or an explicit CPU-only map")
        if isinstance(device_map, dict) and not device_map:
            raise RuntimeError("AWQ Jittor CPU backend rejects an empty device_map")
        values = device_map.values() if isinstance(device_map, dict) else (device_map,)
        if not values:
            raise RuntimeError("AWQ Jittor CPU backend rejects an empty device_map")
        for value in values:
            is_cpu = value == "cpu" or (isinstance(value, torch.device) and value.type == "cpu")
            if not is_cpu:
                raise RuntimeError(f"AWQ Jittor CPU backend rejects non-CPU/unknown device_map value: {value!r}")

    class WQLinear_Jittor_CPU(base_cls):
        """AutoAWQ-compatible Jittor backend with Native-matched BF16 buffers."""
        _jittor_awq_backend = "autoawq-gemm-jittor-cpu"
        _jittor_awq_quantized_buffer_dtype = "bfloat16"

        def __init__(self, w_bit, group_size, in_features, out_features, bias, dev, training=False):
            super().__init__(w_bit, group_size, in_features, out_features, bias, dev, training)
            # Native's real WQLinear_IPEX uses BF16 scales/bias for this Qwen2
            # model, though the original safetensors tensors are FP16. Preserve
            # registered buffer names and packed integer bytes; load_state_dict
            # performs the normal source-to-destination buffer dtype conversion.
            self.scales = self.scales.to(dtype=torch.bfloat16)
            if self.bias is not None:
                self.bias = self.bias.to(dtype=torch.bfloat16)

        def forward(self, x):
            if x.device.type != "cpu" or self.qweight.device.type != "cpu":
                raise RuntimeError("WQLinear_Jittor_CPU accepts CPU tensors only")
            if self.w_bit != 4 or self.group_size != 128:
                raise RuntimeError(
                    f"unsupported AWQ shape: bits={self.w_bit}, group={self.group_size}; "
                    "this draft is scoped to the original 4-bit/group-128 checkpoint"
                )
            input_dtype = x.dtype
            # Preserve observed CPU IPEX lifecycle behavior without creating or
            # claiming an IPEX object: training-first stays on the dequant
            # fallback (which omits bias); fresh eval-first applies bias.
            if not hasattr(self, "_jittor_awq_first_forward_seen"):
                self._jittor_awq_first_forward_seen = True
                self._jittor_awq_training_first = bool(self.training)
            # Reuse AutoAWQ's canonical unpack/reorder/dequant implementation;
            # torch here is the verified Core torch namespace, not Native PyTorch.
            def _forward():
                weight = dequantize_gemm(
                    self.qweight, self.qzeros, self.scales, self.w_bit, self.group_size
                )
                weight = weight.to(dtype=input_dtype)
                result = torch.matmul(x, weight)
                if self.bias is not None and not self._jittor_awq_training_first:
                    result = result + self.bias.to(dtype=result.dtype)
                if result.dtype != input_dtype:
                    result = result.to(dtype=input_dtype)
                return result

            if self.training:
                return _forward()
            with torch.no_grad():
                return _forward()

    WQLinear_Jittor_CPU.__name__ = "WQLinear_Jittor_CPU"
    WQLinear_Jittor_CPU.__qualname__ = "WQLinear_Jittor_CPU"
    WQLinear_Jittor_CPU.__module__ = __name__

    def validate_environment(self, device_map, **kwargs):
        # Transformers 4.57.6 rewrites GEMM -> IPEX on a CPU-only host.
        # Let the stock validator perform its availability/device-map checks,
        # then restore the public checkpoint's GEMM format for our route.
        _require_cpu_device_map(device_map)
        version_before = self.quantization_config.version
        # Stock CPU validation mutates GEMM to IPEX but does not check that an
        # IPEX kernel can actually be imported. We use this only for stock
        # availability bookkeeping, then restore GEMM for our explicit route.
        result = _ORIGINAL_VALIDATE(self, device_map, **kwargs)
        if version_before == AWQLinearVersion.GEMM:
            self.quantization_config.version = AWQLinearVersion.GEMM
        return result

    validate_environment._jittor_awq_cpu_patch = True
    quantizer_awq.AwqQuantizer.validate_environment = validate_environment
    # Transformers imports this symbol during AWQ module conversion.
    awq_gemm.WQLinear_GEMM = WQLinear_Jittor_CPU
    _INSTALLED = True
    return {
        "backend": "autoawq-gemm-jittor-cpu",
        "installed": True,
        "class": "awq_jittor_cpu.WQLinear_Jittor_CPU",
        "checkpoint_format": "AutoAWQ GEMM packed int4, group_size=128",
        "packed_integer_buffers": "int32 preserved",
        "scales_and_bias_module_buffer_dtype": "bfloat16 (matches observed Native Qwen2 WQLinear_IPEX lifecycle; source shard is float16)",
        "native_ipex_imported": False,
        "validation": "explicit CPU-only device_map guard; stock CPU GEMM-to-IPEX rewrite restored to GEMM; no claim of IPEX validation",
    }
