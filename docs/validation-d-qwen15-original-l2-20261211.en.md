# Group D: Qwen1.5 GPTQ original two-prompt L2

Official node: `tests/test_align/test_template/test_llm.py::test_qwen1_5`, upstream ff512877.

Reuse original pytest Native242461.0 and candidate244340.0: one pass, no failures or skips each, with four CUDA inference outputs per backend. The original function runs default and jinja templates without the MiniMind text-equality assertion; its original assertions are retained.

Candidate255918.0 uses one RTX4090 on qh04, physical GPU1/logical cuda:0. Both original FP16 prompts (20/43 tokens) produce151936 finite last-token logits each, bitwise identical to independent Native244952.0. Original atol=0.01/rtol=0.01 remain unchanged. There are168 genuine GPTQ modules,50 CUDA parameters,745 CUDA buffers,48 official Flash calls and zero fallback. All57 SiLU CUDA guards pass, covering gradients, extremes, autocast and18 frozen component cases.

Exact model: Qwen/Qwen1.5-0.5B-Chat-GPTQ-Int4, revision1f356c3c37d8d887f177adb4432743f20ad394ad, weight SHA256 f91df20a46835c4544005b2c40f49aa11982039478a17cf85dde5c93daea643b. The two array SHA256 values are697eedbbe947231bf9653bdfd88a03713177d7cd2b8d589d8bc6a7586197c1ae and f1756812578eab370884b421cbcfa1e900891e896d92ad811bbb183d891ebb7d.

Configuration is task-private qwen15-silu-unified-1adf60-20261211-r2, inheriting validated ATen-order mean/CUDA rsqrtf/RMS, official FlashAttention060c9188 with Cutlass dc481792, FP16/head_dim64/sm89, UNFUSE_FMA and no fast-math. The unified CUDA SiLU opmath fix retains gradients and autocast behavior. Acceptance applies to this recorded configuration. L3 is inapplicable; no L4 threshold or default-installation claim is added. Historical failures remain available. Prior passing originals and Native are not replayed.

[Machine-readable evidence](../support/evidence/d-qwen15-original-l2-20261211.json) · [Private-core patch](../support/evidence/d-qwen15-silu-unified-20261211.patch)

Independent audit: support-unit-sol-d/evidence/qwen15-silu-unified-20261211/job-255918/jittor/root-independent-complete-node-audit.json. It reads both complete arrays, verifies all elements and exact file bytes, and checks the original JUnit/device logs.
