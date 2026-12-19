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
