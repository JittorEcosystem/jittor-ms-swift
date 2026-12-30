# Two training batches before LoRA merge · CUDA L2/L3

`tests/export/test_quant.py::test_lora_merge_export_minimal` · MS-Swift `ff512877` · Qwen2-0.5B · Transformers 4.56.2 · PEFT 0.17.1

The original pytest passes remain 233605.0 and 234003.0. The numerical comparison uses independent native PyTorch 2.11.0+cu130 and [Jittor 96f5a7508](https://github.com/King-Wood-Shen/jittor/commit/96f5a75084cb370b9cb6d3a65c6669aa024f8dd6). Each step used one RTX 4090. The test runs two updates with a batch size of one, followed by merge, export and inference. It has no fixed response or timing assertion.

Steps 291830.0 and 291837.0 loaded each batch and its starting adapters from 280799.0. They stopped before backward to capture training logits. All 290 frozen parameters and one buffer matched. Both used CUDA seed 42. All 24,461,696 FP32 logits matched exactly across the two batches. All values were finite, zero positions matched and none exceeded absolute and relative tolerances of 0.01.

The separate consecutive training pair 280799.0 and 290243.0 used each backend's own gradients. The integer token IDs, labels and masks have no input gradients. Both batches matched on loss (0.9942354559898376 and 2.07731032371521), gradient norm and token accuracy. All 336 trainable tensors received gradients at both steps. The first gradients matched exactly. The second had 42 differing values, at most 0.0000152587890625, with no tolerance or zero-mask failures. Evaluation loss was 2.3277664184570312 on both sides. No candidate backend fallback occurred.

[Merge and generation evidence](a-merge-optimizer-20261222.md) covers the exported weights and all 155 generated tokens. The optimizer comparison below completes the CUDA L3 evidence for the two updates.

| Step | Host · GPU | Elapsed | Receipt SHA-256 |
|---|---|---|---|
| 280799.0 | cscg-qh13 · 0 | 00:00:27 | `4190e07431cd0bc6d5c950fc02d969e2a41f8ed7d104c12c876baec4a534ca24` |
| 290243.0 | cscg-qh04 · 1 | 00:25:29 | `064d4133ffb3e537f6f468fe88816f799361e354fa56fc8a23fef6fdd7d76cd6` |
| 291830.0 | cscg-qh04 · 5 | 00:00:22 | `e44711b41e2d58c880f824777627eb34c040b8b486efc3e98269e0be0002e7f8` |
| 291837.0 | cscg-qh04 · 7 | 00:22:19 | `1a17033a2cd0158dd3f26046357e52c967dcdbb9d43a198a1d9c3d5f6e2560e1` |

## Two training updates · CUDA L3

The [native first update](b-lora-native-firstupdate-reference-20261216.en.md) from 269884.0 matched the 336 first gradients and updated tensors from 280799.0. Step 292136.0 replayed the archived candidate gradients from 285026.0, identical to the first gradients of the continuous training run. All 336 updated parameters and 672 AdamW moments matched the native reference exactly, with zero fallback. This replay adds a missing state observation and does not count as a second training run.

The consecutive training pair 280799.0 and 290243.0 matched at both losses and gradient norms. The scheduled rates were 0.00005 and 0. At the second update, 39 parameter values and 64 moment values differed. All were within the declared tolerances with matching zero masks. The original test ends after two updates, merge and inference. It has no resume or performance assertion. Acceptance covers this path only. The readback in 291729.0 used reconstructed state. Neither resuming the old candidate file nor continued training is claimed.

- 292136.0 · cscg-qh04 · GPU 1 · 1 × RTX 4090 · 00:08:03 · SHA-256 `ab05e972cf66375c1ed6cf4df787863baebf6c12509f967ccecf5e24a8d95ebf`
