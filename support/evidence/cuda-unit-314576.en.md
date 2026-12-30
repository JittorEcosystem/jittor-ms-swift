# Embedding training on CUDA

[Original runs](a-embedding-candidate-original-269015-20261216.md) established L1 and L3 with PyTorch 267216.0 and Jittor 269015.0. On cscg-qh04, 314576.0 ran the unchanged pytest from initialization on one RTX 4090, without restoring training state. One test passed with zero backend fallbacks in 1,818 seconds of Slurm step time. Peak memory was not measured. There is no resume or performance requirement in this example. L4 is inapplicable.

The L2 comparison used exact equality. With Transformers 4.56.2, BF16 and FlashAttention 2, all 392 initial adapter tensors and 437 ordered input batches matched the paired manifest from 279388.0. The run retained 1,745 training and 17 evaluation examples. All 437 training losses matched the native windows below. The recorded RNG states also matched for batches 5–437. At every fifth update through 110, all 392 FP32 adapter tensors and both Adam moments matched the live CUDA values and the original native checkpoint hashes. All 25,872 comparisons passed. The saved optimizer counters, scheduler position and RNG fields were checked.

Separate controlled gradient checks covered all 392 trainable tensors after each microbatch in windows 1–4 (279431.0 and 287234.0) and 97–100 (313130.0 and 313785.0). All matched exactly. Gradients were not archived for every microbatch. These checks do not add pytest passes.

`tests/train/test_embedding.py::test_embedding` · Swift `ff512877`

| Microbatches | PyTorch Step |
|---|---|
| 1–4 | 279431.0 |
| 5–8 | 307435.0 |
| 9–20 | 309761.0 |
| 21–40 | 310585.0 |
| 41–420 | 311088.0 |
| 421–437 | 314310.0 |

- pytest source SHA-256 `e55239be19717f3317349ed5552cda0c6b3af55636ddfcdcd9965d0c7df86d93`
- JUnit SHA-256 `dd7e8c4f281c93c9f39fc89b5ae0737a4216cd6bd04d654a65bbdaaa6a5f70f8`
- 314576.0 SHA-256 `c6a5615a779791398cb8b9dc9ec96445ffa726dff5d019d6fd3b1f7ca85931b2`
