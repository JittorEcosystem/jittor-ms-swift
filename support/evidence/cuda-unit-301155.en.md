# PaddlePaddle/PaddleOCR-VL · CUDA L1 · 2026-12-24

[`tests/test_align/test_vllm_vlm.py::test_paddleocr_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

The isolated adapter used Q/K slices and spawned workers.

One RTX 4090 ran the original test in Step `301155.0` (exit 0). JUnit recorded one pass, no failures, errors or skips. The worker reported 905,601,648 parameters as Jittor Vars on cuda:0. Parent and worker fallback counts were zero. This verifies execution in the recorded environment only. Numerical parity and performance remain unverified.

- Model revision `7be429b3f1190ec11211000b0f349f3268cfee40`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- JUnit SHA256 `c71402c6679f1702b53b958cbe067ad15040029e1d04fa77c4a3ea06b579cfec`
- Receipt SHA256 `9cc4082dafc2f7c9f098c42e1522ebddf4bcad6d8461e395f3f517cc70163394`
- Worker evidence SHA256 `bc0f5b8b7b3249b9fa97c138d4666474601330606cf1dcbcbb9f023d5e22ed91`

## Native functional control · 2026-12-26

Step `306565.0` completed on cscg-qh04 with one RTX 4090 and exit status `0:0`. The unchanged test passed once with no failures, errors or skips. The native worker reported 943,350,384 PyTorch parameters on cuda:0 without loading Jittor. A private alias preserved the original model name for Swift registration. All 16 snapshot files were verified.

PyTorch 2.9.1+cu128, vLLM 0.14.1 and Transformers 4.57.3 were used for this control. The earlier Jittor run used vLLM 0.29.0 and Transformers 5.13.0. The official test prints the response without asserting its content. The native response stopped after 30 tokens. The Jittor response continued beyond that text. The parameter counts differ as well. After evidence collection, shutdown logged an NCCL cleanup warning and an engine exit error. Both the worker receipt and Slurm exit status were successful.

[Control record and SHA-256 hashes](cuda-unit-301155-native.json). This adds no unit count, numerical alignment or performance credit.

## Vision output and token divergence

Native step `316013.0` on qh10 and Jittor step `316020.0` on qh17 each used one RTX 4090. The probes recorded the original 64-token limit and set the diagnostic generation limit to 30 tokens. The prompt, 743 expanded positions, pixels, grid and stopping settings matched. Both vision outputs had shape 1 × 2916 × 1152. The native output used BF16 and the Jittor output used FP32. Their value digests differed, as did the first logit vectors. The evidence does not isolate the effects of version, precision or kernel choice.

The first 17 generated IDs matched. At token 18 the native model selected 821 and Jittor selected 22496. Both stopped on ID 2 after 30 and 27 tokens respectively. One additional score observation after the candidate stopped was excluded from the generated length. The candidate probe exited with `1:0` because the expected 29-token prefix did not hold. No candidate score exists at step 30. The official tests were not rerun. Numerical, performance and full acceptance counts remain unchanged.

[Scores, placement and raw file digests](paddle-prefix-316020.json)

## Visual position interpolation

Native step `316285.0` on qh10 and Jittor step `316278.0` on qh04 each used one RTX 4090. Each run observed 196 tensors using the saved pixels and grid and reproduced its earlier visual output. All 329 shared parameters matched after conversion to FP32, with 110 storage dtype differences. Only the native model listed an additional packing position table.

All 3,359,232 patch projection values matched. The first difference occurred in bilinear interpolation from 27 × 27 to 54 × 54. Native returned BF16 and Jittor returned FP32, with 3,130,356 differing values. Rounding the saved interpolation result to BF16 using nearest even and rounding again after adding the patch projection reproduced both native digests offline. Subsequent layers and generation still need verification. These probes generated no text and leave acceptance counts unchanged.

[Device records, layer differences and tensor digests](paddle-vision-316278.json)

## Interpolation output precision

[Isolated step 316452.0](paddle-position-316452.json) used one RTX 4090 on qh11. Only the interpolation result was cast back to the BF16 dtype of the position table. The value before casting matched 316278.0. All 3,359,232 values in each of the patch projection, position and combined embedding tensors matched 316285.0.

The first difference moved to the first LayerNorm of block 0, with 1,551 unequal values and maximum absolute error 0.00390625. All 27 visual block outputs differed. The final output returned to BF16 but still differed numerically. This run generated no text and leaves full acceptance counts unchanged.

## Vision normalization and attention

[Reduction probe 317127.0 and vision pass 317167.0](paddle-layernorm-317167.json) ran on qh06 and qh04 respectively, each with one RTX 4090. Both retained the BF16 interpolation profile from 316452.0. Of 36 reduction orders, only mode 1 matched the first LayerNorm output from native step 316285.0 bit for bit.

In the vision pass, all 3,359,232 first LayerNorm values and 10,077,696 QKV projection values matched. Among 196 observation points, the first mismatch occurred at the attention output of block 0. All 27 block outputs and the final vision features differed. The backend recorded zero fallbacks. These probes generated no text, did not rerun the official test and receive no full acceptance credit.

## Separate operator checks for the first vision block

The [rotation and attention records](paddle-attention-318892.json) cover 3,359,232 elements per tensor. V from the last 1,152 columns of each saved candidate projection row in 317167.0 matched V from native 317406.0 and candidate 317404.0 byte for byte. The rotated Q and K digests from standalone step 317548.0 also matched the native inputs.

Attention replay used saved native Q, K and V. Step 318721.0 failed with 403 differing outputs. In 318892.0 the sm80 and sm89 builds ran on the same RTX 4090 and both matched every native output. With the earlier candidate inputs from 317404.0, both still differed at 5,382 positions.

[Chained replay 326446.0](paddle-chain-326446.json) used one RTX 4090 on qh04. The sm89 attention kernel consumed the rotated Q and K device buffers directly and V from the same saved candidate projection (317167.0). All 3,359,232 elements in each of Q, K, V and the output matched native 317406.0. They differed from the earlier candidate 317404.0 at 339, 341, 0 and 308,857 positions respectively. Step 326433.0 used a stale script path and 326440.0 overwrote the V variable with a temporary pointer. The corrected replay covered the first vision block only. Full-model generation remains unverified for this change.

[Vision step 326577.0](paddle-vision-326577.json) ran the chained rotation and attention in all 27 blocks on one RTX 4090 on qh06 with zero worker fallbacks. The probe retained BF16 position rounding and CUDA layer normalization. Shapes and dtypes matched native 316285.0 at all 196 sites. The first ten value digests matched. The first difference moved from first-block attention in 317167.0 to the first MLP. All 186 remaining digests differed. The 329 shared parameters matched after FP32 expansion, with 110 dtype differences and one additional native position embedding. This probe generated no text and establishes no numerical acceptance.

[First MLP check](paddle-mlp-327127.json) used one RTX 4090 per step. Native step 326914.0 on qh04 reproduced the attention output projection, second layer normalization and MLP output. Candidate step 327080.0 on qh06 used the same normalized input and four checked weight and bias tensors. It reproduced the MLP output of 326577.0 with zero fallbacks. The first linear output already differed from the native digest before GELU. In native step 327127.0 on qh07 the linear output with bias matched the candidate digest when BF16 reduced precision reduction was disabled. Six other variants failed to match. The default profiles still differ and full model generation quality remains unverified.

[Second linear layer](paddle-fc2-327222.json) used a common activation. Steps 327164.0 and 327222.0 each used one RTX 4090. Native tanh GELU matched the candidate FP32 path. The explicit BF16 expansion matched the default candidate. With the tanh output fixed and native BF16 reduced precision reduction disabled, 216 of 3,359,232 default outputs exceeded 0.01 + 0.01 times the absolute reference. FP32 projection cast back to BF16 changed 25,096 values with zero violations. Enabling reduced precision reduction in the reference gave 2,081 and 1,596 violations respectively. Candidate fallbacks were zero. This check covers only the first MLP and leaves the full test status unchanged.

[First vision MLP replay](paddle-mlp-327417.json) reused the normalized inputs and native outputs from 326914.0. Candidate 327417.0 used one RTX 4090 on qh04. Both biased BF16 projections requested the first cuBLASLt heuristic with a 1 MiB workspace cap. The tanh approximation of GELU ran in FP32 before conversion back to BF16. Output digests matched the native reference at the first projection, activation and second projection. Candidate fallback count was zero. This replay covered only the first layer.

[Full vision tower replay](paddle-vision-327480.json) applied the checked biased projections and activation across all 27 vision blocks. Candidate 327480.0 used one RTX 4090 on qh04 and reused pixels and grid from native 316285.0. Shapes, dtypes and FP32 value digests matched at all 196 observations including the final vision output. Worker fallback count was zero. All 329 shared parameters matched after FP32 conversion, with 110 storage dtype differences and one additional packing position table on the native side. This replay did not generate text.

[Vision tower in generation](paddle-bridge-327578.json) used one RTX 4090 in 327578.0 and the earlier native 30-token diagnostic in 316013.0. The original request specified 64 tokens and the diagnostic capped generation at 30. Pixels, grid, all 743 positions and the vision tower output matched. Language input embeddings and first scores differed. Only the first four generated tokens matched. At position five the native and candidate IDs were 274 and 2647. The candidate stopped at token 14 with ID 2 versus native length 30. The worker recorded zero fallbacks. The prefix assertion failed with exit code 1. Generation remains divergent.

[Projector check](paddle-projector-327707.json) ran the candidate BF16 normalization and both linear projections in the request path on one RTX 4090 in 327707.0. The diagnostic retained the 30-token limit from 316013.0. Vision output and language input embeddings matched native exactly. First-step scores still differed. At position five the IDs remained 274 for native and 2647 for candidate. The candidate stopped at token 14 and failed the prefix assertion with exit code 1 and zero worker fallbacks. The language model computation remains under investigation.

[Language forward comparison](paddle-prefill-327785.json) used one RTX 4090 in 327785.0. The same 743 positions and embeddings were followed by the four tokens generated in common. A single causal pass used the original weights with Torch 2.11 and separate or packed projections. Both variants matched the first five native top tokens. Against incremental decoding in 327707.0, maximum score differences were below 0.21 for the first three steps and above 4.9 for steps four and five. This known-prefix check does not validate free generation or identify the cache as the cause.

[Incremental cache observation](paddle-cache-327821.json) recorded the final cache block at the first and last layers on one RTX 4090 in 327821.0. Language inputs matched native. Position 42 appeared twice in the outer forward trace. As valid length grew from 745 to 746, the preceding slot changed at 189 key entries in the first layer with its value vector intact. The last layer changed at 256 entries each for key and value. Earlier slots in the block stayed unchanged. Scanning integer rotary offsets with the model frequencies gave the lowest mean complex magnitude error at −42 for that first-layer key. The fit does not identify the responsible write. The instrumented run matched 17 native tokens, stopped at token 24 and failed the prefix assertion with zero fallbacks.

[Automatic replay comparison](paddle-replay-327989.json) used two separate single-GPU runs. In 327904.0 the second forward at position 42 ran during graph capture. The first layer received identical input keys and rotary coefficients. The second write equaled the unrotated key, changed 189 entries and persisted into the next step. Run 327989.0 disabled Jittor automatic replay after checking that the request enforced eager execution. Positions 41 through 44 appeared once each. All 16 prefix checks on the first and last layers retained the preceding keys and values. The run matched 17 consecutive tokens against 316013.0, generated 27 tokens and failed the prefix assertion with zero fallbacks. This diagnostic capped generation at 30 tokens. The original limit was 64.

[Per-step comparison with matched versions](paddle-matched-328022.json) used vLLM 0.29.0 and Transformers 5.13.0. Native PyTorch 2.13.0 run 328022.0 and candidate run 327989.0 with automatic replay disabled each used one RTX 4090 on qh04. Both had 905,601,648 parameters and identical pixels, grids, positions and 743 expanded input tokens. The generated text and all 27 tokens matched, including terminal token 2. Both top-two score gaps at step 18 were 0.0625. The largest absolute score difference over 27 steps was 0.21875. Vision output and embedding digests differed. The candidate had zero fallbacks. Both probes capped generation at 30 and failed the length and prefix check against the older reference. The official limit was 64. This comparison grants no official or numerical credit.

[Patch projection comparison](paddle-conv-328085.json) used one RTX 4090 on qh04 per new step. On vLLM 0.29.0, 328072.0 reproduced the native vision output of 328022.0. All 329 vision weights matched 327989.0 in shape and value digest after conversion to FP32. Storage types differed for 110 weights. The first difference occurred in the patch projection, with 365 of 3,359,232 entries differing by at most 0.015625. In 328080.0, native BF16 convolution matched the native record whether bias was added separately or included in the call. With identical BF16 operands, 328085.0 reproduced the candidate with cuDNN implicit GEMM algorithm 0 and the native record with precomputed implicit GEMM algorithm 1. The historical algorithm selections were not recorded.

## Official request after the fixes

[Candidate 328155.0](paddle-official-328155.json) and [native 306565.0](cuda-unit-301155-native.json) each passed one original pytest on one RTX 4090 on qh04. The harness provided the three inference imports that the upstream module defines only in its script entry point. Source, image, weights and the 64-token limit were unchanged. Prompt IDs matched, the expanded length was 743, and all 30 generated IDs and the response text matched. Both stopped at EOS 2. Both described a lack of tabular data and omitted the cat. The test prints the reply without an accuracy assertion. Credit covers the L1 call and response behavior for this configuration only. Caption accuracy, numerical parity and performance remain unverified. Backward, optimizer and training recovery checks do not apply to this inference case.

The isolated candidate used Q/K slicing, BF16 patch convolution, position interpolation, normalization, visual attention and projection adaptations. It disabled automatic replay under eager execution. The worker held 905,601,648 Jittor parameters on cuda:0. Parent and worker fallback counts were zero. The worker exited after explicit engine shutdown.

In separate 30-token observations on vLLM 0.29.0, all 196 vision records in 328098.0 matched 328072.0. With Triton language attention, 328128.0 and 328098.0 matched all 30 tokens with a maximum absolute score difference of 0.28125. Native FlashAttention run 328022.0 diverged from this candidate at token 18. Earlier failures remain recorded.
