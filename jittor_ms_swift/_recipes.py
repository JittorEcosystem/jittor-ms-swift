"""Declared wheel versions for each isolated ms-swift environment.

The same values drive packaging and installed-version checks. The framework
source, Swift source and optional private wheel digests are separate inputs.
"""

RECIPE = {
    "ms-swift": "4.5.2",
    "transformers": "4.56.2",
    "peft": "0.17.1",
    "accelerate": "1.10.1",
    "trl": "0.26.2",
    "msgspec": "0.19.0",
    "numpy": "1.26.4",
    "pyarrow": "19.0.1",
    "datasets": "3.6.0",
}

_CPU_WHEELS = {"torch": "2.10.0+cpu", "torchvision": "0.25.0+cpu"}
CPU_BERT_GPTQ7_RECIPE = {
    **_CPU_WHEELS,
    "ms-swift": RECIPE["ms-swift"],
    "transformers": "5.4.0",
    "peft": "0.18.1",
    "accelerate": "1.16.0",
    "trl": "0.26.2",
    "numpy": "2.2.6",
    "pyarrow": "26.0.1",
    "datasets": "4.8.4",
    "torchao": "0.16.0",
    "optimum": "2.3.0",
    "gptqmodel": "7.0.0",
}
CPU_QUICK_TEACHER_MATH_RECIPE = {
    **CPU_BERT_GPTQ7_RECIPE,
    "regex": "2026.12.2",
    "msgspec": "0.23.0",
    "math-verify": "0.9.0",
    "latex2sympy2-extended": "1.11.0",
    "antlr4-python3-runtime": "4.13.2",
    "sympy": "1.14.0",
}
# These profiles require the separately reviewed CPU shim identity as well as
# the physical wheels. Other environments retain their own admission rules.
CPU_GPTQ_PROFILES = {
    "cpu-bert-gptq7": CPU_BERT_GPTQ7_RECIPE,
    "cpu-reward-internlm2-gptq7": CPU_BERT_GPTQ7_RECIPE,
    "cpu-quick-teacher-math": CPU_QUICK_TEACHER_MATH_RECIPE,
    "cpu-quick-teacher-math-extended": {
        **CPU_QUICK_TEACHER_MATH_RECIPE, "torchao": "0.16.0+cpu",
        "httpx2": "2.18.0", "httpcore2": "2.18.0", "uvicorn": "0.55.0",
        "openai": "3.65.0", "hf-xet": "1.8.0", "filelock": "4.3.3",
    },
}

_TEXT = {**RECIPE, "transformers": "4.57.6"}
_OCR = {
    **RECIPE, "transformers": "4.46.3", "peft": "0.15.2", "trl": "0.15.2",
    "easydict": "1.13", "torchvision": "0.22.1",
}
_CAPTION = {**_OCR, "transformers": "4.51.3", "qwen-vl-utils": "0.0.11"}
_VL = {
    **RECIPE, "transformers": "5.10.4", "peft": "0.19.1", "accelerate": "1.13.0",
    "trl": "0.29.1", "numpy": "2.3.5", "msgspec": "0.23.0",
}
_PROCESSOR = {
    "qwen-vl-utils": "0.0.14", "qwen-omni-utils": "0.0.9",
    "librosa": "0.11.0", "soundfile": "0.13.1",
}

RECIPE_PROFILES = {
    "default": RECIPE,
    **CPU_GPTQ_PROFILES,
    "cpu-structbert-base3": {
        **_CPU_WHEELS,
        "ms-swift": RECIPE["ms-swift"], "transformers": "4.48.3",
        "huggingface-hub": "0.25.2", "tokenizers": "0.21.4", "peft": "0.18.1",
        "trl": "0.15.2", "accelerate": "1.16.0", "modelscope": "1.40.3",
        "modelscope-hub": "0.7.3", "numpy": "2.2.6", "pyarrow": "26.0.1",
        "datasets": "4.8.4", "msgspec": "0.23.0", "pytest": "8.4.2",
    },
    "cpu-audio-awq": {
        **_TEXT, **_CPU_WHEELS, "numpy": "2.2.2", "triton": "3.5.1",
        "librosa": "0.11.0", "soundfile": "0.13.1", "regex": "2026.12.2",
        "tokenizers": "0.22.2", "pytest": "8.4.2",
        "autoawq": "0.2.9+mswift.gelutanh2.qwen2vllayout1.ropereuse1",
    },
    "cpu-liger": dict(_TEXT),
    "npu-gkd": dict(_TEXT),
    "npu-ocr446": _OCR,
    "npu-ocr451": dict(_CAPTION),
    "npu-caption451": _CAPTION,
    "npu-moe54": {**_CAPTION, "transformers": "5.4.0"},
    "cpu-vllm017-processor": {
        **_TEXT, **_PROCESSOR, "msgspec": "0.23.0", "numpy": "2.3.5",
        "vllm": "0.17.1+empty",
    },
    "cpu-vllm019-processor": {
        **_VL, **_PROCESSOR, "transformers": "5.5.4", "trl": "0.29.0",
        "huggingface-hub": "1.8.0", "compressed-tensors": "0.15.0.1",
        "xgrammar": "0.1.32", "vllm": "0.19.1+empty",
    },
    "cpu-vllm029": {
        **_VL, "vllm": "0.29.0+cpu", "torch": "2.13.0+cpu", "torchvision": "0.28.0+cpu",
    },
}


def profile_version(base, profile):
    """Give each privately generated wheel its own local version."""
    if profile not in RECIPE_PROFILES:
        raise ValueError(f"Unknown integration profile: {profile!r}")
    if profile == "default":
        return base
    return base + "+profile." + profile.replace("-", ".")
