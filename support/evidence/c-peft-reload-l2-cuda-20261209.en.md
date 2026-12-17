# PEFT LoRA reload: independent CUDA numerical parity

[中文](c-peft-reload-l2-cuda-20261209.md) · [English](c-peft-reload-l2-cuda-20261209.en.md)

The exact ff512877 original passes all phases on native Step249628.0 and candidate Step249716.3, each allocated one RTX4090. The original checks72 LoRA tensors, not random base weights. The candidate replays the genuine native72-parameter LoRA initialization, with matching names, shapes, dtypes and artifact SHA256. All144 captured original operand pairs pass rtol=1e-5,atol=1e-8 with maximum absolute error0. Original algorithms, FP32 precision and assertions remain unchanged; all compared operands are CUDA tensors and candidate fallback stays0.

Actual candidate source is c78fb259437ad0a6d1dcef35aa9b701aa3c60271, distinct from recipe-declared2656f4954c50a72e751c86ab014083036d97bcd0. This certifies original adapter conversion/save/reload values, not base RNG equivalence or training. Original loss/backward/optimizer and performance requirements are absent. Existing L1 is reused; one L2 is added. This previously accepted CPU node moves to CUDA without increasing the C accepted total. Runtime PR3 remains Draft pending CUDA core/smoke, default-pin acceptance and the full C goal remain open.

`tests/tuners/test_peft.py::TestPeft::test_lora_reload_by_peft`

[Evidence / 证据](c-peft-reload-l2-cuda-20261209.json) · [Fixture](../../tools/unit_peft_reload_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_peft_reload_cuda_l2/compare_reload_l2.py).
