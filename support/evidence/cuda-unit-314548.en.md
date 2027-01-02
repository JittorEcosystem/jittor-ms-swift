# Qwen2-VL-7B-Instruct · Full · CUDA L1

[`tests/train/test_freeze.py::test_full_aligner`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

Jittor 2.0.2 · Transformers 5.13.0 · Qwen/Qwen2-VL-7B-Instruct `ddf2be4`

Single-GPU functional control. The native PyTorch reference is 314071.0. Jittor step 314548.0 used one RTX 4090 on cscg-qh04. Both job and step exited successfully. The test requested devices 0,1. The allocation guard kept device 0 visible. Two-GPU execution, numerical parity and performance remain unverified.

The upstream test and assertions were unchanged. The run used local copies of the original model, COCO and Alpaca inputs and individually checked images. The Jittor entry point used tensorboardX for training logs and exposed existing gradient clipping functions under the public names required by Accelerate. All parameters were on cuda:0 during training. Both backbones were frozen. Only the 44,575,744 aligner parameters were trainable. The run used 38 training and two validation examples, completed five updates and saved a checkpoint. Backend fallback counts were zero before and after. JUnit recorded one pass in 806.666 seconds with no errors, failures or skips.

[Archived training logs](align-first-sample.json) show the same 156 input IDs and labels for the printed example under Transformers 5.13.0. The logs do not establish identical batches. First-step loss was 2.416 on PyTorch and 7.392 on Jittor. Token accuracy was 50.68% and 4.063%, respectively. The reported training losses were 1.297 and 7.611. Numerical parity remains unverified.

A [CPU probe of the two rotary modules](align-meta-317239.json) used the same Jittor source revision listed in the training log. In the meta context, the empty tensor used by Transformers reported CPU. Both modules were marked initialized during `post_init()`. Native PyTorch deferred initialization. The training log did not record these flags. This probe does not establish the cause of the five-step loss difference.

SHA-256

- raw.log `8cce8527f43d532a2f88b6bb968ae26160ecb1b3f02ad5d9952e2f44cb9166c7`
- receipt.json `7437386894fa16a713fdfb51b614964c9ca25ee4201f0088c61488f6665c8ecd`
- junit.xml `6c7eba5feb09720a4f969eafced73a4da5e97589922ef1421302f14bdf3213aa`
- device `f1d663b973b1ac8722deaea83b5906428ee3ea90323ce67d22dcc547b1f59ccb`
- sacct `bdf368ac92d0023b017f495a275c342bd895db6fc2ffae60e82788804cfa1c5b`
- step `b7ddeea3d9bb907348ab0aae69ec29e9f6ccefda094b37f973d85b74661c0087`
- test_freeze.py `5b765906cd054fdfdb43b3963148a95c90896ad90cc8186bbccdc8d389fc4b36`
- launcher manifest `233bb94a58f00cda19141be5f0d9a712175d5ce9bed729ebcfcc59eb72bc8bbe`
- model-00001-of-00004.safetensors `57c566fc889d84bdcf417ef4c55e9c40838008c91b557359305962d7327097c8`
- model-00002-of-00004.safetensors `f278e86aacba76e805e1166d99ddcc0ac47e1ca83d3e157e1b009bade61ca235`
- model-00003-of-00004.safetensors `50d60789ca411774c169cf35960d605ea9a134cc1982cf4a89ffa3ed55d901fb`
- model-00004-of-00004.safetensors `c7011994019686eb3d9401a8999babddab0dadb83e26e1392e35a788e49e1847`
- trainer_state.json `7a4e56439c120871ecf0c9e91a0225f673635951387028700df1802875e805ee`
- optimizer.pt `c04e8b5f17d3c63361812e4950f2643735b2c1628b5b6eb12ce394f8c8e41a30`
- scheduler.pt `c8cbe1029ce58a9aa5bbe8ef1efcb936afcb4894e7eb9e4a4fb9d3eb38c64123`

## Sampling order and rotary frequencies

After restoring 148 rotary frequency values and matching the sample order, [326492.0](full-aligner-326492.json) segfaulted after two updates on one GPU on qh04. Prefetch and forward execution overlapped. The cause remains open. With serial loading, [326575.0](align-326575.0.json) matched the order of all 19 microbatches in native 314071.0. The five-step pytest passed on one RTX 4090 on qh11 with zero fallbacks. Native and candidate first losses were 2.416 and 2.421. Evaluation losses were 1.495 and 1.502. Frequencies were restored manually. Full gradient and optimizer trajectories remain unverified.

[Step 326894.0](align-326894.0.json) used one RTX 4090 on qh04 with serial loading and no manual rotary frequency replacement. The five-step pytest passed with zero fallbacks. All 19 microbatches followed the order in 314071.0. Native and candidate training losses were 1.297 and 1.298, evaluation losses were 1.495 and 1.508, and first gradient norms were 1.516 and 1.481. Full gradient and optimizer parity remains open.

[Paired five-update traces](align-trace-327102.json) came from 327102.0 and 327102.1 running sequentially on one RTX 4090 on qh04. Both pytest runs passed. The candidate loaded data serially with zero fallbacks. All six trainable tensors matched at initialization, as did the inputs for 19 training and two evaluation batches. The visual rotary buffer matched. Both language rotary buffers matched the digests of [previously compared arrays](a-operator-localization-20261212.json). Each had one difference among 64 FP32 values, about 2.91 × 10⁻¹¹ in absolute value.

The error limit was 0.01 + 0.01 × the absolute reference value. All 846,939,136 gradient values and 222,878,720 values each for parameters and both AdamW moments met that limit. Zero status differed at 443,936 gradient positions and 53,371 positions in each moment. Of 21 losses, the first evaluation batch exceeded tolerance with an absolute difference of about 0.016005. Functional acceptance stands. Numerical acceptance remains open.

[Text-only evaluation replay](align-text-327302.json) used the first evaluation batch without parameter updates. Steps 327302.0 and 327302.1 ran sequentially on one RTX 4090 on qh04. Both inputs matched the corresponding historical batch. Swift created a black placeholder image for the text-only input, invoked the visual merger once and added its output mean multiplied by zero to the text embeddings. Both contributions were zero and the language model inputs matched exactly.

The first language block had a maximum absolute difference of 0.03125 within the original tolerance. The second block had two violations. Native loss was 0.590715 and candidate loss was 0.606720. The absolute difference exactly matched the discrepancy after five updates. Candidate fallbacks were zero. This isolates a reproducible difference before parameter updates. The first two language blocks remain under investigation.

[First evaluation batch attention traces](align-sdpa-327491.json) used paired steps 327420.0 and 327420.1, then 327491.0 and 327491.1. Each pair ran sequentially on one RTX 4090 on qh04 with zero candidate fallbacks. The first pair reproduced the earlier outputs of both decoder blocks. The first internal tolerance violations were 25 values at the first gate projection. The second pair matched exactly on the rotated queries and keys and all three inputs to scaled dot product attention. Both used causal grouped-query attention with 28 query heads, four KV heads, sequence length 51 and zero dropout. The first observed difference was the attention output, within tolerance at maximum absolute error 0.0078125. These observations do not establish that this difference alone explains the loss discrepancy.

[Attention backend replay](align-sdpa-backends-327548.json) ran on one RTX 4090 on qh04 in 327548.0 with the saved queries, keys and values. In both memory layouts the native default and forced FlashAttention reproduced 327491.0 exactly. Forced cuDNN differed at 549 values. The native math implementation differed from candidate 327491.1 at 587 values. All supported comparisons stayed within tolerance. Output agreement does not independently identify the kernel used during the historical runs.

[Candidate forward comparison](align-forward-327634.json) used one RTX 4090 on qh06 in 327634.0. The first evaluation batch before any updates made 28 no-grad BF16 FlashAttention calls. Language inputs matched 327302.0. First-layer attention differed from 327491.0 at 292 values with maximum absolute error 0.001953125. Candidate loss 0.60152394 differed from native 0.59071499 by 0.01081, within the preset tolerance of 0.01591. Fallback count was zero. This probe did not test backward or full training.

[Compiler option replay](align-compiler-327737.json) used one RTX 4090 on qh04 for 327737.0 and reused the first-layer inputs from 327491.0. Compiling the FlashAttention kernel with and without NVCC fast math yielded identical output hashes. Both differed from native at 292 values with maximum absolute error 0.001953125. This option had no effect on the observed batch.

[Initial weights and the first two accumulated gradients](align-gradient-328568.json) · 328568.0 and 328568.1 ran in sequence on one RTX 4090. All 730 initial parameter tensors matched in name, shape, dtype and value digest. Two language rotary buffer digests still differed. The candidate used a serial loader with zero fallbacks. Both input batches matched and all 89,151,488 gradient values met the preset tolerance. After the second microbatch, 26,662 positions were zero only on native and 27,332 only on the candidate. The maximum absolute difference at these positions was 0.00126648. This probe stopped before the first update. The prior full run still has an out-of-tolerance validation loss.

[Merger inputs and outputs](align-merger-329232.json) · Steps 329232.0 and 329232.1 ran sequentially on one RTX 4090. Both input batches and all six trainable tensors matched. Before the first merger normalization, 884,922 of 1,213,440 and 450,121 of 599,040 values exceeded tolerance. The discrepancy was already present at the vision encoder output. With activation hooks, the second accumulated gradient had 53,622 positions where only one backend returned zero. This probe stops before the first update. The full training comparison remains open.

[Vision encoder and residual replay](align-vision-329481.json) · Steps 329481.0 and 329481.1 compared the first batch on one RTX 4090. Image inputs and patch embeddings matched exactly. The first block’s norm1 and attention outputs were within tolerance. Its norm2 output was the first observed point with 13 values outside tolerance. The 32nd block output had 884,922. Steps 329534.0 and 329534.1 replayed norm2 on one GPU with matching weights, bias and epsilon. With the native residual, all candidate values were within tolerance. Replaying the candidate residual reproduced the same 13 discrepancies. Normalization amplified input differences. The operator responsible for the residual differences remains unresolved.

[First vision attention block](align-sdpa-329695.json) · Each native and candidate pair ran sequentially on one RTX 4090. In 329612.0/.1, replaying the native normalized input matched the QKV projection exactly. Rotary embeddings also matched. Reconstructed inputs in 329662.0/.1 had different gradient flags. The controlled replay in 329695.0/.1 matched gradient flags and every Q, K and V value across both segments (468 and 480 positions). Maximum absolute SDPA output differences were 0.00390625 in each segment, within tolerance. Repeating the candidate calculation in the same mode reproduced its output. Turning gradient tracking off changed the candidate output while the native output stayed identical. This first-batch forward probe leaves backward and full training acceptance open.

Steps 329755.0 and 329755.1 traced both segments on the same RTX 4090. The native backend selected FlashAttention with and without gradient tracking. The candidate called `_MemoryEfficientAttention` with gradients enabled and `_composite` with detached inputs or tracking disabled. Both segments reproduced the comparison metrics from 329695. The maximum absolute difference after output projection was 0.0078125, with no elements outside tolerance. This forward trace leaves the cause of the training discrepancy open.

[FlashAttention in the first visual block](align-flash-329861.json) ran sequentially on one RTX 4090 at qh04 in 329861.0 and 329861.1. With the training score threshold set to zero, all four candidate calls used FlashAttention with zero fallbacks. The native and candidate image logs contained nine and eight entries respectively, with matching hashes for the first eight. Both segments matched exactly when supplied with native Q, K and V. With each side's own inputs, 52 values already differed at the first normalization, all within tolerance. The two attention outputs differed at 7 and 399 positions. Projection and residual stayed within tolerance, with 271 zero-mask differences in the residual. The second normalization had 11 values outside tolerance and a maximum absolute difference of 0.25. This configuration covers only the first forward batch. The training discrepancy remains open.
