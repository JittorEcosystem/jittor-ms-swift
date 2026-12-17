# Group D MiniMind2: complete CUDA L2 for the original frozen prompt

Official node `tests/test_align/test_template/test_llm.py::test_minimind`, MS-Swift 4.5.2 at `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. The model is `gongjy/MiniMind2`, revision `7f766192e51e906828bf982f54d5cf0537f6c69e`. FP16, the original frozen 25-token prompt, and the 0.01/0.01 budget are unchanged.

Candidate `255838.1` used one RTX 4090 and all 16 decoder layers. All 6,400 last-token logits are finite and bitwise identical to independent Native `242345.0`: maximum absolute error 0, no over-budget values, 16 Flash forwards, fallback 0. Both array files have SHA `1eeccc44842eff42cb1630afa1a6c059586cb38e3f8b27613fd98f60a5705505`.

The original official pytest functional stages are reused from Native `242260.0` and Jittor `243323.0`: each has one pass, no failure or skip, all 146 parameters on cuda:0, and the original Swift/Jinja response-equality assertion passing. The original module rewrites the visibility string; allocation and actual parameter placement establish single-card use. L3 does not apply to this inference test. No performance threshold was requested, so no L4 credit is added. L2 covers the assigned original frozen 25-token prompt only.

The task-private core now shares one CUDA FP16/BF16 SiLU FP32-opmath and final-cast boundary across function and native module entries, with a stable derivative and preserved FP32 autocast behavior. All 57 real CUDA guards pass; all 18 original frozen function/module/repeated-call cases are bitwise native. The verified 768-column RMS protocol and pinned official FlashAttention build are retained. The registry alias, dependencies, core patches and build conditions remain part of this recorded configuration; this is not a default-installation or other-prompt claim.

The earlier 1/6400 failure and the first repair's gradient/autocast failures remain preserved. Diagnostic passes were not counted as a complete node; the node is added once after the actual full L2 passed.

[Machine-readable acceptance](d-minimind2-original-l2-20261211.json) · [Core patch](d-minimind2-silu-unified-20261211.patch)
