# Qwen2-7B PT logprobs acceptance boundary

Native original `263594.0` passed on qh06 / one RTX 4090: JUnit 1 passed, zero failures/skips, pytest 55.281s. Genuine PyTorch 2.13.0+cu130, a real CUDA tensor probe and absence of Jittor before/after execution were verified. The original model, revision, configuration, inputs and assertions are preserved. Retain the missing pytest-timeout failure at `263492.0`; the retry only reused the cached 2.3.1 wheel after login-node collection of the exact original node.

Offline comparison reuses candidate `263404.0` and Native original logs: each nonstreaming/streaming request has 21 printed tokens with identical tokens, bytes and top-5 order. All 252 printed logprob scalar pairs satisfy `.01/.01`; maximum absolute errors are `9.5367431640625e-7` and `3.814697265625e-6`, respectively. This establishes only API values actually printed by the original client. Raw full-vocabulary logits and loaded-parameter value witnesses remain missing; complete full-model L2, default installation and whole-node acceptance remain open. Existing candidate L1 is reused and all support counts remain unchanged.

[Full evidence](../support/evidence/b-qwen2-7b-logprobs-original-l1-20261214.en.md).

The [full-vocabulary and loaded-parameter comparison](../support/evidence/b-qwen2-7b-pt-l2-20261218.en.md) on 2026-12-18 establishes L2 and full acceptance for this configuration.
