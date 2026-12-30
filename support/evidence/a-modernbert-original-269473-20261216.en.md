# ModernBERT original Jittor L1/L3 acceptance

The original `tests/train/test_cls.py::test_bert` passed on Step 269473.0 on one RTX 4090 at qh04, with zero skips. Native original evidence from 263929.0 is reused.

Jittor completed 990 microsteps and 248 Trainer updates with SDPA, FP32 parameters and FP16 AMP. There were 244.0 Adam updates and 4.0 AMP skips. All five checkpoints were read back, and the final checkpoint executed all 20 original inference samples on CUDA. The framework fallback count was zero.

The run used CUDA source 9896a644 plus the bundled FlashAttention publication patch. With `JITTOR_TORCH_DISABLE_FLASH_ATTN=1`, the runtime omits the bundled FlashAttention package and distribution metadata. ModernBERT selects SDPA through its original configuration. Deployment tests cover the default behavior.

Original L1/L3 pass. L2 and applicable L4 remain open. See the [evidence](a-modernbert-original-269473-20261216.json) and [configuration patch](a-modernbert-original-269473-20261216.patch).

## Data order and initial classifier

After 279386.0 failed to import flash_attn.layers, 279426.0 used the original SDPA environment without the optional FlashAttention package. The check used one RTX 4090 on cscg-qh04 for 463 seconds, core 168bd96c0 and Transformers 4.56.2. No backend fallback or optimizer update occurred.

The two ordered dataset hashes matched both archives. Input ID hashes matched all five positions recorded by native 263929.0 (1, 2, 3, 4 and 38), including shape [2, 3141] at position 38. Native position 668 was never archived. Only classifier.weight differed among 138 initial parameter hashes. The check leaves the original 269473.0 result and training L2 status unchanged. Receipt SHA-256 `9b3b35b1ba3d274dc44280af4145a228d12bab60c766ea30ac4d133737f62433`.

## Truncated normal initialization

279514.0 reproduced a second scaling of the absolute bounds followed by clipping on a 2 × 768 FP32 tensor. Only 92 distinct values remained, with standard deviation 0.002552 versus 0.031927 for native. [The compatibility fix](https://github.com/King-Wood-Shen/jittor/commit/deefcebed7f7402b80b7e550e7ed31605ca8722b) samples on the target device using the inverse CDF. The corrected probe had standard deviation 0.031901 and 1,536 distinct values. Its sample differed from native at all positions.

279641.0 passed five CUDA tests covering generator replay, dtype, trainability, aliasing and bounds. The ModernBERT classifier had 1,536 distinct values, standard deviation 0.031870 and peak magnitude 0.072044. No backend fallbacks occurred. The classifier hash still differs from the native archive. Both steps used one RTX 4090 on cscg-qh04, taking 459 and 608 seconds respectively. No training update or new L2 credit.

- Native SHA-256 `80a8ee764f2e4478bac079865b0c94b51e0f191e663b43f7e6b47f975fc5fc2a`
- Jittor SHA-256 `adbc417cb4237f345acdb19b0d3ff2a72819313bc09cb484f4974c1ebc73cde6`

## First backward pass

279905.0 used one RTX 4090 on cscg-qh04 for 1,274 seconds. The candidate loaded the native classifier weight. Both sides matched all 138 initial parameter hashes from 263929.0 and shared the first microbatch of input IDs, attention masks and labels. The training steps returned 0.18377686 (native) and 0.15039957 (candidate).

Before the first optimizer update, all 138 gradient tensors had finite values and all differed. The FP16 AMP gradients were captured before unscaling. The norm of their difference divided by the native norm was 1.142928 across 149,606,402 elements. Zero positions differed at 793 elements. Candidate backend fallbacks were zero. Training L2 remains open.

- Native SHA-256 `c83b6459c6413edff71a27dd6f3387fb5039d08abc9520da8656738d9e244d17`
- Jittor SHA-256 `818c7a53709b803415ee71521b3752050a17f7cbe8d5339e50d886e9e227efa0`

## FP32 LayerNorm under FP16 autocast

279953.0 captured the first forward pass on cscg-qh04 (841 seconds). The first observed difference preceded attention. In 279982.0 on cscg-qh06 (509 seconds), a single token repeated at the original shape reproduced the old candidate output exactly. Embedding lookup was exact. With autocast enabled, the relative error after LayerNorm was 4.39e-4. Disabling autocast only for LayerNorm reduced it to 8.26e-8.

[Core c69c1a310](https://github.com/King-Wood-Shen/jittor/commit/c69c1a310038f820ded37e30c070b0cee0276443) protects FP32 intermediates for FP32 inputs under Torch autocast. Step 280024.0 on cscg-qh04 (875 seconds) passed four CUDA forward and backward tests covering FP16 and BF16 autocast with and without bias. The single-token error fell to 9.68e-8. All steps used one RTX 4090 each.

The candidate reused the shared classifier and the native forward reference from 279953.0. Relative errors use the native norm as denominator. Neither run updated parameters.

| Output | Before | After |
|---|---:|---:|
| `model.embeddings` | 0.0003976375 | 5.475609e-08 |
| `sdpa.0.out` | 0.001371409 | 4.989933e-05 |
| `model.layers.0.0` | 0.00086465 | 0.0005478533 |
| `model.layers.15.0` | 0.2742708 | 0.002434812 |
| `model.layers.21.0` | 0.282551 | 0.0023377 |
| `classifier` | 0.8644872 | 0.002403693 |

## Gradient check after the LayerNorm repair

280053.0 on cscg-qh04 used one RTX 4090 for 1,052 seconds. Only the candidate ran, reusing the native gradients from 279905.0. All 138 starting parameter hashes and the first batch matched after loading the shared classifier. The candidate returned 0.18382153 versus native 0.18377686, with zero backend fallbacks.

Before unscaling, the relative gradient error fell from 114.29% to 0.56% and the count of one-sided zeros fell from 793 to six. Three were in attention projections (layers 5, 17 and 20), one in the layer 13 MLP and two in the prediction head. All gradients were finite. This check stopped before the optimizer update. It does not close training L2.

Jittor SHA-256 `8f9053e59910729e23a5cd2e641ca319adeda9982faca561a54f30cd364a87d1`

## Mixed residual arithmetic

At 280102.0, adding two FP16 increments of 0.5 to FP32 256.0625 under autocast returned 257.0 instead of 257.0625. With BF16 increments it returned 256.0. Both candidate outputs reported FP32. [Core d3d164c79](https://github.com/King-Wood-Shen/jittor/commit/d3d164c798659cf342ec3d578a787483d8fe5630) preserves the promoted arithmetic for mixed FP32 and half tensor sums and differences. The probe and four CUDA tests passed at 280164.0. Both steps used one RTX 4090 on cscg-qh04 for 450 and 925 seconds respectively.

Reconstructing both residual additions in block 0 from each run's own operands gave 82,919 mismatches against FP32 at 280024.0 and none at 280164.0 across 82,944 values. This verifies arithmetic within the candidate. Compared to the native reference at 279953.0, relative error at block 15 fell from 0.2435% to 0.1381%, while classifier error rose from 0.2404% to 0.3499%. No optimizer step ran.

Step 280253.0 repeated only the candidate backward comparison after the residual repair, using the shared classifier and native 279905.0 reference. On one RTX 4090 on cscg-qh04 it took 1,137 seconds with zero backend fallbacks. The returned loss was 0.18367997. Relative gradient error went from 0.5627% to 0.5168%, while zero mismatches rose from six to nine. This is a first-microbatch diagnostic. Training L2 remains open.

Jittor SHA-256 `279b2997df8cd600cd75e5f039ae15b545479da39cd139fa626469b68871e965`

## Classifier forward and backward replay

Step 284347.0 took 476 seconds on one RTX 4090 on cscg-qh04. [Candidate 90a30b8f4](https://github.com/King-Wood-Shen/jittor/commit/90a30b8f49b6337419fe89787ab77a9aeb7d69cc) preserved FP32 GELU intermediates and used ordered FP32 Welford and scale-gradient reductions for short rows of scale-only LayerNorm. The CUDA regression passed with zero backend fallbacks. All four forward and seven backward comparisons matched the head trace from 284106.0 and the GELU gradient from 284269.0 bit for bit. Encoder gradients and optimizer updates remain unverified in this replay. Training L2 remains open.

SHA-256 (report.json) `0ee8467d644e0aeb0948c31b3d9e279d3721ef24b183ecf7e1fde1ec6e1370d0`

## Encoder layer 0 with gradient tracking disabled

Step 291843.0 verified native FP32 LayerNorm statistics against the layer 0 MLP input normalization output from 291836.0. The input shape was 2 × 54 × 768, with scale, no bias and epsilon 1e-5. With gradient tracking disabled, [candidate f138d575b](https://github.com/King-Wood-Shen/jittor/commit/f138d575b2a28c5a8fc9470b35793a218c809e6c) used the ordered CUDA reduction. Step 292430.0 matched all 82,944 native values exactly, resolving 34,845 differences from 286948.0. Three CUDA regression tests passed. The replay recorded zero backend fallbacks. Both steps used one RTX 4090 on cscg-qh04. The statistics check took 3 seconds on GPU 3 and the candidate took 460 seconds on GPU 0. This checks one normalization operation. Full training L2 remains open.

292430.0 · report.json SHA-256 `bd207f7d2965a0c134b786a2f26c57fab9ead8e3a5ec12d1c6a0becc7aa95678`

## First microbatch encoder forward pass

Step 292504.0 took 706 seconds on one RTX 4090 (GPU 0, cscg-qh04), with zero backend fallbacks. All 224 encoder hashes through the final normalization matched the saved forward observations from native cuDNN diagnostic 291836.0. All six head observations differed, starting at the input to head.dense. Against default native step 285241.0, 226 observations still differed. Full training L2 remains open.

292504.0 · report.json SHA-256 `9cccf72287377913965078a9f2d6585a32cb75c3455a0fb94c31ac1fb0cd9e2e`

## Masked pooling

After the mixed precision multiply and divide fix, 890 pooled values still differed in 292578.0. Step 292590.0 ran for 424 seconds on one RTX 4090 (GPU 4, cscg-qh04) with 06f22c16e and JITTOR_TORCH_ORDERED_SEQUENCE_SUM=1. Four regression tests passed with zero backend fallbacks. Replaying the final normalization output from 292504.0 matched all 1,536 head input values in the controlled native cuDNN record 291836.0. This replay covers pooling only. The default backend and full training remain open.

292590.0 · report.json SHA-256 `75969852375915e199c5227282846fa4d910d09d25bf8687984c4853f98cca22`

## Isolated classifier head replay

Step 292802.0 took 491 seconds on one RTX 4090 (GPU 2, cscg-qh04). Candidate 06f22c16e verified all 138 initial parameters and the first batch. It replayed the saved head input from default native step 285241.0 and the pooling output from 292590.0. For each input, the six observations at the inputs and outputs of the dense layer, normalization and classifier matched their respective references exactly, with zero backend fallbacks. The second reference came from native step 291836.0 with cuDNN selected. That step failed its attention backend identification assertion after saving the forward data. Full training and the default encoder remain open.

292802.0 · report.json SHA-256 `8eeac4d9e176db85c778a98c42bc31f5e842992693d8e2c3c0b9588b372b84ba`

## 294303.0

Step 294303.0 ran for 532 seconds on one RTX 4090 (GPU 1, cscg-qh04). Jittor 06f22c16e verified 138 initial tensors, dataset order and first-batch inputs, then used the classifier head input and output gradient saved in native step 292856.0. The output, input gradient and four parameter gradients matched exactly with zero backend fallbacks. This replay excluded encoder backpropagation and parameter updates.

report.json SHA-256 `8681e7b8fa007ad996b0a77d60452a3fd4b3d197da2452510d41e727f50c4e41`
