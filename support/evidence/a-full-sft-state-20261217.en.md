# Full SFT update and checkpoint · CUDA L2/L3

## One-step numerical comparison · CUDA L2

This result reuses the original L1 and L3 runs. Independent native PyTorch step 281883.0 and Jittor 756d0dc3c step 291629.0 used Transformers 4.56.2, BF16, math SDPA and seed 42. The native run disabled split-K for 72 biased linear layers. All 290 initial parameters, buffers, inputs and the count of 93 valid tokens matched. The candidate called the original upstream function directly and used its own backward gradients for the update. It saved a checkpoint, evaluated the model and passed the original assertion. This controlled measurement adds no separate pytest pass.

All 14,281,984 training logits and 494,032,768 gradient values matched exactly. Of 494,032,768 updated values, 384,877 differed by at most 0.0000152587890625. All comparisons met absolute and relative tolerances of 0.01 with identical zero positions and finite values throughout. Training losses were 1.000524 and 1.000524, evaluation losses were 2.325958 and 2.321134, and evaluation token accuracies were 0.445596 and 0.450777. The candidate recorded zero backend fallbacks. Acceptance covers one training step only. Resume, multi-step training and performance remain outside scope.

Each step used one RTX 4090. Slurm elapsed times and receipt digests follow.

- 281883.0 · cscg-qh11 · 35 s · SHA-256 `afed13a134544fbb9ecc5992b37d49c2e7ce911d268d9d6fcc4d97c492a31560`
- 291629.0 · cscg-qh04 · 1079 s · SHA-256 `fea3fedde438f8eb75da82bf5c4969a928043eef12021606b1a612b80c222c59`

## Earlier measurements

[tests/train/test_sft.py::test_full_sft_minimal](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

The L1 results from native `190689.86` and Jittor `190689.87` are reused. Slurm `274341.0` collected the missing state evidence on one RTX 4090 with a verified CUDA UUID. Jittor `aa853acb2b2da8995dae10edcd6cf6195bd5ab5d` passed the original assertion in the unchanged file, 1/1 in 547.81 seconds under pytest. DataLoader warned that the compatibility layer used one prefetch thread.

- `Qwen/Qwen2-0.5B` revision `64c24a46f4b9bed1f6b918e328cd1e4554784ce7`, `AI-ModelScope/alpaca-gpt4-data-zh#20`. Batch size and gradient accumulation were both 1. Input IDs, labels and mask each had shape `[1, 362]` on `cuda:0`.
- All 494,032,768 BF16 parameter elements were trainable. Loss was 1.8702369928359985. All 290 parameter tensors had gradients. One AdamW update at 1e-5 changed 242 tensors. All 988,065,536 moment elements resided on CUDA. Fallback count stayed at zero.
- Hashes matched the archive for all 16 files in `checkpoint-1`. All 290 saved tensors matched the live model. The output head shared its weight with the token embedding. Optimizer, scheduler and RNG state survived lossless readback. The raw archive contains 4,956,611,613 bytes.
- L3 covers the original single step and save. Resume, paired numerical agreement and performance remain unverified. No new L1, L2, L4 or full acceptance.

| SHA-256 | |
|---|---|
| `test_sft.py` | `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3` |
| `observer` | `99fec69a34173a50b5cc27e935bc60bd830a8fef16fdec91411be23590968c40` |
| `state-acceptance.json` | `49ed866b9b91f8fdac6b7210e36a965ed52127ea92bea55ff9e44255cfb531f5` |
| `raw-preservation.json` | `1ece1881fd7e6386bdcb447ffdfdeff7b5ed536d355e7ec076882f536880a5c9` |
| `junit.xml` | `174bb81e2c09b415e04fe584d4185c0869d127f1785c600a88920032130cc101` |
| `model.safetensors` | `1c6792273f05886ab02320e28601b7d0d28b80df9e393925f3213563a1e236c3` |
| `optimizer.pt` | `9616e9dae44a3ec27863d9ee8e3bf11b1cf7be8c9e42e210226e89d8645189c6` |
| `rng_state.pth` | `f238e01684cd1060c0c9d055e20076853f0b2c52891b029b9a0e17b9e734db19` |
| `scheduler.pt` | `2a520226185d4511a241bacffdf24ee10cf3482f8e03ac8ac377d068ba8569e7` |

## Single-step training comparison on a matched batch

PyTorch 281215.0 (28 seconds) and [Jittor eb4c0ff26](https://github.com/King-Wood-Shen/jittor/commit/eb4c0ff26559412b7cda10f5a35c0dab76495c10) 281219.0 (1,541 seconds) each used one RTX 4090 on cscg-qh04. They used the upstream training arguments with Transformers 4.56.2, BF16 full reduction and explicit cuBLAS. Native attention was restricted to cuDNN. Step 281217.0 captured the verified first batch and stopped before training. The candidate's own batch already matched before replay. This new pair had 140 tokens and 93 targets, distinct from the 362-token historical L3 batch. All 290 initial parameters and buffers matched.

Losses were 0.991164 and 0.999296. Token accuracy was 70/93 and 69/93. With absolute and relative tolerances of 0.01, 6,548,818 of 14,281,984 logits and 6,501 of 494,032,768 gradient values exceeded tolerance. Relative gradient error was 9.05%, peak absolute error was 0.48828125 and 56 zero-mask entries differed. All updated parameter values were within tolerance, with a maximum absolute error of 0.000030517578125. The candidate had zero fallback. Training L2 remains open.

SHA-256 (281215.0 / 281217.0 / 281219.0) `bd8b8120b780a663d9036983a58d7335e073447fb48c001a81ca6b4614718a60` / `ad44c317141adf0ce8565020d404c1a60ec4b6e53f45933518a9aefc7c1b0d91` / `d4f6ca68e86ec783d239c0dd4cd370109f90a4e2bfa9714f8a0b6a9bc5169407`

## First-layer bias and reduction

Each step used one RTX 4090 on cscg-qh04. Step 281262.0 replayed the 140-token batch across 24 layers without gradients. The first normalization and Q projection matched exactly. K and V differed at 1,804 and 6,695 values. On frozen inputs in 281271.0 the native K and V matched rounding the matrix product to BF16 before adding bias.

Step 281275.0 separated BLAS selection from split-K. With FP32 reduction, explicit cuBLAS with split-K disabled matched the candidate on all three projections. cuBLASLt with split-K permitted matched the native baseline. In 281282.0 disabling split-K only for native biased linear forwards matched the candidate from 281262.0 at all 41 observations, including all 24 layer outputs. This comparison did not test backward.

SHA-256 (281262.0 / 281262.0 / 281271.0 / 281275.0 / 281282.0) `c68fafba9a4e6d53404dcc570b1f7ae4ba0b08da6224e8d85a4509343af7cd0c` / `e158c07c52d21bde613f8a2ae2f59a6a51fcf82a07b37af61f6d856e9d8c0844` / `2eb25af73c69d4db44e7e743bfa24fc1e95032080027b31a7e80747de2417950` / `5057d70cf86c2e406d7e760ef98fea5ddcad8a4082487a0ff428bf74e9768539` / `d11bac4fac2d857408f9c462e42a68186cfdcad4c2856fc81ec4200395b0f606`

## Training with controlled bias reduction

Steps 281284.0 and 281288.0 used one RTX 4090 each on cscg-qh04 for 27 and 1,030 seconds. Native PyTorch disabled split-K only for the 72 biased linear forwards. Jittor eb4c0ff26 disabled the optional FlashAttention extension. The input batch, denominator, initial parameters and buffers matched. With these settings both training losses were 0.995609224 and token accuracy was 69/93. Evaluation losses were 2.322634 and 2.325166.

At the same absolute and relative tolerances of 0.01, all 14,281,984 logits and 494,032,768 updated parameter values were within tolerance, with matching zero masks. Of the logits, 15,545 differed in value. Of 494,032,768 gradient values, 101 exceeded tolerance and 53 zero positions differed. Peak gradient error was 0.0322265625 and relative L2 error was 1.337%. The candidate had zero fallback. Training L2 remains open.

SHA-256 (281284.0 / 281288.0) `c2b81fcc22f29f828d5f7d1b50c26448d26c13bed7fc55ba3a98ccf7e8cccca6` / `b5d758c702b60eb6b1568a717679e939b3d925f9176d82e1cf157c9805e3b872`

## First-step gradients with math SDPA

Step 285189.0 ran on one RTX 4090 on cscg-qh04 for 901 seconds. Jittor 756d0dc3c and native step 281883.0 used Transformers 4.56.2 and math SDPA. Initial parameters, buffers, batch and denominator of 93 matched. The candidate replayed the archived batch after its own inputs produced matching digests. Native loss was 1.0005239248275757 and candidate loss was 1.0005238056182861. All 494,032,768 gradient values matched exactly, including zero positions, with zero backend fallbacks. This diagnostic stopped before the optimizer step. Training L2 remains open.

SHA-256 (281883.0 / 285189.0) `afed13a134544fbb9ecc5992b37d49c2e7ce911d268d9d6fcc4d97c492a31560` / `e9d104dd1ba1eb4a4123b596c663f6c136b8d647f6fcb74bbdf31b232362a794`


## First update with archived gradients

Step 285915.0 ran on one RTX 4090 on cscg-qh04 for 775 seconds with Jittor 756d0dc3c, Transformers 4.56.2 and math SDPA. It reused the native gradients from 281883.0 that matched 285189.0 exactly. All 14,281,984 logits matched. Of 494,032,768 updated parameter values, 384,877 differed, with a maximum absolute difference of 0.0000152587890625. None exceeded the original absolute and relative tolerances of 0.01, and all zero positions matched. There were no backend fallbacks. This diagnostic tested the optimizer separately from backpropagation. Training L2 remains open.

SHA-256 (285915.0) `826ae0f21089b874dfcbe020c0ae4bbd20f93cff7abbe52c1861f79b51984735`
