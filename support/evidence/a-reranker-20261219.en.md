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

## CUDA AdamW checkpoint readback

Step `278220.0` on cscg-qh04 used one RTX 4090 (GPU 3) for both reranker checks in 7 min 47 s. After the CPU moment placement failure in `278178.0` and `278180.0`, a five-element probe (`278193.0`) isolated the device mismatch. With [e158a7fdc](https://github.com/King-Wood-Shen/jittor/commit/e158a7fdc5d2b41a66d54b6744ac2a1f0d968afc), both native PyTorch and Jittor separately produced identical parameters after update 201 from same-device and CPU state in FP32 and BF16.

For each checkpoint from `277380.0`, all six file hashes matched. We reconstructed 504 CUDA parameters in archive order and checked their values and shapes. All 1008 AdamW moments loaded from CPU matched the target device, dtype and expected finite values. Step counters and scheduler epoch and learning rates matched. Every parameter changed between adjacent archives. Backend fallbacks were zero.

This check used a LambdaLR container for state only. It did not validate the schedule formula, restore RNG or resume full training. L1 remains unchanged.

| Step | Learning rates | Readback receipt SHA-256 |
|---|---|---|
| 200 | 7.507541123606333e-05, 7.507541123606333e-05 | `ae752572981599e48a99b4662f8c731b1d3cfcc03d7ecb1111418d0670832821` |
| 400 | 2.5151049946307636e-05, 2.5151049946307636e-05 | `edbdf3dabc61d6990e5cd42c5e07448b2f161e6679bc0d5f9ef8b72d8804a844` |
| 600 | 6.831087073166931e-10, 6.831087073166931e-10 | `171f6044f745344498a8e07d2cc56357b4510da32a5de7a8a156f08fbe95d479` |
| 601 | 0.0, 0.0 | `9fc41ccc3c4b30d8f2ae7f660afac4f9e83b84383f385aa856d4284dc54f8d60` |

## CUDA random state and cosine schedule replay

Step `283186.0` on cscg-qh04 used one RTX 4090 (GPU 1) for 404 seconds across both rerankers with Jittor `e158a7fdc` and Transformers 4.56.2. All seven archives passed file hash checks. Restoring Python, NumPy and framework CPU and CUDA random states twice per checkpoint reproduced the saved states and the same Python, NumPy and 32-value CUDA samples.

For `277380.0`, the two parameter groups followed the cosine schedule from step 200 through 601 with zero warmup and a base learning rate of 0.0001. Absolute error stayed below 1e-16 at each step. Each interval ended at the next archived learning rate. Only the scheduler advanced. No model training resumed and no backend fallback occurred. L1 remains unchanged.

Combined report SHA-256 `7e8b0f61cdf4cb3bb53a11aeb4131bbc882fe364e722dedace20c71da95eaab6`
