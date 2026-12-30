# Qwen2.5-Omni · Text and image components

`tests/test_align/test_template/test_vision.py::test_qwen2_5_omni`

Segmented Qwen2.5-Omni replay matched the native logits for nine text predictions and 25 image predictions. Official L2 remains open.

PyTorch `258540.1` · qh10 · 1 × RTX 4090

Jittor `280465.0` · qh04 · 1 × RTX 4090

9 × 152,064 · atol = rtol = 0.01 · [SHA-256](b-astra2-omni-text-20261220.json)

The Jittor CUDA diagnostic reconstructed request 0 from the original 20 token IDs and verified each text weight against the archived parameter hashes. It used the cached attention keys and values, selected tokens greedily and compared the nine vectors after generation. FlashAttention recorded 252 hits with zero misses. No backend fallback occurred. Peak sampled usage was 15,092 MiB.

In the separate layer replay, 280448.0 reproduced the native first vector. The decomposed RMSNorm in 280439.0 first changed the block output at index 12. Step 280460.0 localized the first BF16 discrepancy to the normalization after attention. The existing fused kernel in 280462.0 restored the first vector. This experiment does not establish the cause of every discrepancy in the older integrated build.

The test file was not rerun. The original comparison on 258540.1 and 258540.3 remains failed with 307,475 text and 2,175,002 image-request values outside tolerance per template. This component result leaves the official L1 status and all acceptance counts unchanged.

## Segmented image request comparison

The 771 input tokens, image grid and BF16 pixels of request 1 matched the archived digests. Each step below used one RTX 4090 on qh04.

- Native steps 280484.0 and 280492.0 ran vision and decoding separately and reproduced all 25 vectors from 258540.1.
- Candidate 280494.0 used cuBLAS 12.2 and matched the patch output and all 32 vision blocks. Step 280500.0 isolated the merger discrepancy to the final biased projection. Replaying that projection with isolated cuBLAS 12.4.5.8 in 280546.0 matched all 729 × 3,584 values.
- With these candidate visual features, 280547.0 still had 1,696,819 logits outside tolerance. Step 280555.0 found 1,222,061 different values at the first Q projection with 12.2 and none with 12.4.
- Step 280560.0 used cuBLAS 12.4.5.8, cuDNN 9.19 and a private cache. Greedy decoding matched 700 layer digests and all 3,801,600 logits over 25 steps. Sampled decode peak was 17,438 MiB. Vision and decoding recorded 1,376 and 700 FlashAttention hits respectively.

This replay used separate loading stages and two library configurations. Full model residency, both templates and a single official execution remain unverified here. Steps 280513.0, 280515.0 and 280520.0 failed library isolation checks and remain recorded.

## CUDA buffer and reduction probe

On one RTX 4090 per step, `283541.0` reproduced the CUDA filter but failed exact comparison on 8 of 12 diagnostic sums. Step `283675.0` folded the upper half of each 64-element row into the lower half repeatedly on CUDA. The filter, inverse frequencies and all 12 sums matched the explicit CUDA reference from `281468.0` byte for byte with zero fallback. Against the historical default initialization, 7 filter values, 2 frequencies and 8 sums still differ. This [isolated probe](b-astra2-omni-reduction-20261221.json) does not establish full-model L2.

## Standalone CUDA checks against native default initialization

Both checks used the default initialization arrays saved by `281468.0` and ran on one RTX 4090 each. Step `291939.0` evaluated the Kaiser window on symmetric coordinates and normalized the filter with a four-column reduction. All 12 sinc values and 12 filter coefficients matched bit for bit. Step `291977.0` used double-precision range reduction and the SLEEF 3.8 expkf polynomial. All 64 inverse frequencies matched bit for bit. These standalone kernels leave Jittor integration, audio positional embeddings and the combined reduction under default initialization unverified. [Device and numerical evidence](b-astra2-omni-initialization-20261223.json)

On one RTX 4090, `292083.0` used the candidate filter and inverse frequencies above. All 12 diagnostic sums matched the default reference bit for bit. These sums use only the first 12 rows and 64 columns of the position table. On one RTX 4090, `292277.0` compared the full 1,500 × 1,280 table and found 108,274 unequal FP32 values. After BF16 conversion, 87 differences remained across five frequency channels, starting at zero-based row 62, column 760. Full audio inference and official L2 remain unverified. [JSON](b-astra2-omni-position-20261223.json)

In isolated step `292798.0`, Intel MKL 2024.2.0 computed the exponential, sine and cosine on the host. One RTX 4090 packed the position table and converted it to BF16. All 1,920,000 values in each of FP32 and BF16 matched the default initialization reference bit for bit. This verifies initialization only. Official full-model L2 and L4 remain unverified. [JSON](b-astra2-omni-vml-292798.json)

In `292863.0`, external initializers wrote Jittor CUDA tensors on one RTX 4090. Jittor multiplied and reduced them. All 12 filter coefficients, 64 inverse frequencies, 12 mixed sums and 1,920,000 position values per format (FP32 and BF16) matched native default initialization bit for bit. The probe did not load the full model. Official L2 and L4 remain unverified. [JSON](b-astra2-omni-join-292863.json)

Step `292886.0` ran for 17 seconds on one RTX 4090. The probe loaded the output head and token embedding weights separately into Jittor CUDA tensors, each 1,039.5 MiB. It read up to 2,048 BF16 rows per block, converted them to FP32 on the host and updated SHA-256 in row order. Reading and hashing 75 blocks per tensor took 2.720 and 2.707 seconds respectively. Both digests matched `258540.1` and `258540.3`. Free memory did not decrease at any block boundary. These samples cannot exclude transient peaks within a block or establish that the full model fits on one GPU. [JSON](b-astra2-omni-read-292886.json)
