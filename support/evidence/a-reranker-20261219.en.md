# test_reranker · CUDA L1

`tests/train/test_embedding.py::test_reranker` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `e55239be19717f3317349ed5552cda0c6b3af55636ddfcdcd9965d0c7df86d93`

`Qwen/Qwen3-Reranker-4B` · `14f36843fc02cea94c1e0c59b6ae0ab1f9b9ebe2` · `MTEB/scidocs-reranking#10000`

Both runs completed 601 steps using the original split, evaluation every ten steps, length limit of 4096, batch size two and eight accumulation steps. Both verified the same 18 model files and two dataset splits.

Final metrics are loss, MRR and nDCG, in order. Both runs used FlashAttention. The candidate process loaded the compiled extension.

- PyTorch 2.11.0+cu130 · FlashAttention 2.8.3 · 0.11767989 · 0.9235119 · 0.94237562
- Jittor · 0.12106396 · 0.92607624 · 0.94425888

The requested sample count exceeded the available rows, so the original configuration repeated samples. GPU-free Steps 277380.1 and .2 verified 504 finite tensors and 252 nonzero LoRA B tensors per adapter at steps 200 and 400. Step 277380.3 archived and verified optimizer, scheduler and RNG state at both checkpoints.

GPU-free Step 277380.4 archived steps 600 and 601. All six file digests per checkpoint matched the training output manifest across all four checkpoints. The candidate data loader warned about single-thread prefetching.

checkpoint-601 · adapter_model.safetensors SHA-256 `bf41414ddfed21a6dacf51058a907b13dea05e2dac114d2483dcc46df738f2f6`

| Framework | Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch | 277237.0 | cscg-qh11 · 1 × RTX 4090 | 4882.200 | `84b9be1be2928ea60373dae4b1abb52d126b51f70fb09347775ddde86c820567` |
| Jittor 2.0.2 | 277380.0 | cscg-qh06 · 1 × RTX 4090 | 12265.057 | `4b1650e47eff2bda3f8691015c0ff23ef23ed3b3d9bd9bd0ed1cd7b1695ff8c5` |

The original test passed once on each backend with no errors, skips or expected failures. All 532 upstream file digests were unchanged during candidate execution, with zero backend fallbacks. Acceptance covers functionality only. Stepwise numerical parity, resume and performance remain unverified.

[Jittor 459e89c13](https://github.com/King-Wood-Shen/jittor/commit/459e89c137e82ba0beb811d1e633e97b9b94769b) · official.json SHA-256 `fa590cd86cff1b472d4808e6b409490b0c5c4e61eeb92547f04a64bcabfbeef4`
