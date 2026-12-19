# InternVL2.5-1B-MPO image test on CUDA

`tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo`

The original English and Chinese assertions passed on both sides. All 362 trace records match by shape, dtype, device and value hash. This verifies the repaired profile through L2. Pinned counts and the earlier L1 evidence stay unchanged.

| Run | Step | Host | Elapsed | Sampled peak |
|---|---|---|---|---|
| PyTorch | 274612.0 | cscg-qh06 | 00:00:27 | 3178 MiB |
| Jittor | 279267.0 | cscg-qh04 | 00:12:32 | 3156 MiB |

Each step used one RTX 4090. Both visibility checks returned one identical UUID within each step. All 637 BF16 tensors matched the original checkpoint. The cumulative Jittor fallback counter finished at zero, implying zero at entry. The original 0.01 absolute and relative tolerances were retained. Maximum absolute error was zero for all 25 buffers, 269 inputs, one vision output and 67 logits arrays of 151,674 values each.

The saved pixel tensor reported bfloat16. The Torch view reported torch.bfloat16 with the same dtype, values and device. Only the trace used that view. The original pixel tensor went into the model. The runner restored the legacy model alias and script imports with the original test file unchanged.

279013.0 failed on 37 decode steps. Replay 279117.0 reproduced both sides exactly. In 279173.0, the first layer had identical queries, keys and values. Matching native full-context dispatch for a single query removed all 78 differences before projection and all 174 after it. The isolated adapter was applied over 8f5eb88d2. Compilation timed out in 279219.0. The completed run reused the build cache. No performance or training claim is made.

`CUDA BF16, Transformers 4.46.3, CUDA 13, JITTOR_FLASH_ATTN_EXTERNAL_WHEEL_MATH=1, JITTOR_MPO_DENSE_DECODE=1`

[ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [95525caa7](https://github.com/King-Wood-Shen/jittor/commit/95525caa70e9b1fc7a0896b005cfee228c0a97d5) · [JSON](f-astra3-internvl25-mpo-image-profile-20261219.json) · [L1](b-internvl25-mpo-original-l1-20261210.en.md)
