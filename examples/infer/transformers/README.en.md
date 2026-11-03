# Bounded CUDA FP32 inference acceptance

Scope: complete Qwen2.5-1.5B-Instruct weights at revision `3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34`, FP32, eager attention, one CUDA GPU, batch size one, and at most four greedy tokens. Swift is pinned to `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; the framework pin is in `support/training-protocol.json`.

The worker requires a Slurm compute allocation and reuses existing backend import, complete VCS/RECORD identity, Swift source verification, and TF32 helpers. Environments and caches are isolated. Every parameter must be FP32 and physically resident on CUDA, with identical shape and content SHA256 across runtimes. Model files are hashed completely.

Public `TransformersEngine.infer` runs with temperature zero and max_tokens four. A fixed raw input separately exercises public `model.generate` and four incremental KV steps. Each step compares logits against full-prefix recomputation and captures every layer's keys, values, and cache length. TF32 is disabled. Logits and KV tolerances are frozen at `atol=rtol=5e-4`; parameter hashes and tokens require exact equality.

The shell launcher uses task-specific server paths and requires resource and first-JIT permission before submission. Failures retain `result.json` and establish no support. This does not establish support for the entire example directory, multiple GPUs, BF16, other models, or other inference backends.

The pinned official directory has no README. Its six scripts (`batch_ddp.sh`, `bert.sh`, `lora.sh`, `mllm_device_map.sh`, `prm.sh`, `reward_model.sh`) were audited; their complete configurations are outside this acceptance scope.

Acceptance on 2026-11-03: native Torch `150401` and Jittor candidate `150469` both ran on an RTX 4090 / `cscg-qh04`. All 338 parameter names, shapes, and FP32 content hashes matched exactly, covering 1,543,714,304 parameters. Public `TransformersEngine.infer` returned the same four tokens, `The product of `, with `finish_reason=length` and temperature zero. The four `model.generate` greedy tokens matched. All 28 KV layers grew through `[14,15,16,17]`; each runtime's maximum incremental versus full-prefix logit error was `6.0081482e-5` (Torch) and `6.1035156e-5` (Jittor). All 232 cross-runtime arrays passed `atol=rtol=5e-4`: maximum absolute difference was `4.3511391e-5` for incremental logits, `7.9154968e-5` for full-prefix logits, and `5.7697296e-5` across every K/V tensor. Candidate backend fallback count stayed at `0→0`. All 157 Python 3.11 host contracts passed, as did wheel/sdist and package-boundary checks.

This acceptance covers only the Qwen2.5-1.5B-Instruct FP32/eager/single-GPU/four-token configuration. It says nothing about BF16, multiple GPUs, other models, other inference backends, or the entire example directory. Evidence includes complete JSON, parameter records, per-layer arrays, and Slurm accounting for jobs 150401 and 150469; see the CUDA-02 local evidence index.
