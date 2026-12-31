# Qwen2-VL image question answering with LMDeploy · CUDA L1/L2

## CUDA acceptance v2 · official test scope

Accepted for the documented configurations. L1 retains the original pytest assertion that both routes return identical replies. L2 uses the independent native comparisons and four-warp route captures below. Both entry points produced the same reply digest. Each stage retains its own template and runtime versions. The later captures were separate from pytest. L3 does not apply to inference without training or state restoration. The test sets no speed requirement, and we claim no speedup or memory savings. L4 is therefore outside the acceptance criteria. The separate timing check below still failed. Default autotuning remains unverified.

`tests/test_align/test_lmdeploy_vlm.py::test_qwen2_vl` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`Qwen/Qwen2-VL-2B-Instruct` · ModelScope `210a052ed448fdc2886cde305b80c9c8b8cbfcd0` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `275892.0` | qh04 · 1 × RTX 4090 | 18.270 | `58388f1df91febed67e4e015c4ab64d7bb92812c657a864e3c01238018dd297b` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/fd634e62eb3d000a5c73c5a98fd160035b392e1a) · `275807.0` | qh04 · 1 × RTX 4090 | 517.294 | `f6543a062108158f149cdbc08f27927ffed3cbe322a37ee1e89d5243cca1e69f` |

Both runs used the unchanged file, pipeline before Swift, the original image and prompt, the 64-token limit and the exact reply equality assertion. Pytest setup supplied the three Swift names imported at script entry. Digests covered 15 model files. Each run passed one test with zero failures, errors or skips. Both emitted four pending-task warnings at teardown. Native run `275892.0` supersedes historical run `253711.0`, which explicitly closed the pipeline.

Both used the LMDeploy 0.7.1 PyTorch engine in eager mode, with Transformers 4.48.3 for native and 4.56.2 for the candidate. Jittor provided the candidate Torch interface and executed the Triton 3.1 kernels through its CUDA bridge. Both vision forwards consumed Jittor BF16 tensors of shape `[2916,1176]` on `cuda:0` and returned `[729,1536]`. The trace contains 152 model forward returns. Fallback counts were zero at both vision observations and before and after execution. All 532 Swift digests stayed unchanged. Sampled native and candidate memory peaked at 22080 and 21480 MiB respectively.

Retained failures cover missing dependencies `275485.0`, queue waiting `275521.0` and template selection `275564.0`. The private setup includes qwen_vl_utils 0.0.11, the original model name, deferred multiprocessing annotations, no graph pool in eager mode and propagation of producer failures. Single-image repetition lost the Tensor interface in `275604.0`. Step `275688.0` reproduced the error and verified personal fix `fd634e62e` before reaching a two-dimensional rotary kernel failure. Step `275751.0` verified the original CUDA kernel but reached the 380-second model timeout. Step `275807.0` used an 840-second outer model limit and took 16 minutes 03 seconds including compilation. This checks reply equality within each environment only. Cross-environment numerical parity, answer quality, performance and default installation remain unverified.

Execution receipt SHA-256 `5e869e99ac044ac2519dbf235a2e0618324b7ec395cbfcef3b60ff9fb93380d8`, vision trace SHA-256 `1f841d69b64c109234a4f0267d9bec3b641e0090e65dbfa9c4cd37100df3eb0f`.

## Segmented vision comparison

Native `283107.0` and candidate `283111.0` matched at seven checkpoints in the second half of block 1. On one RTX 4090, Jittor step `283298.0` used that native block output and verified rotary embeddings to replay blocks 2 through 32 and the merger. The replay used the 1280-wide BF16 LayerNorm from personal branch commit 5709a03fe and full attention in every block.

The [feature comparison](g-astra2-qwen-vision-20261221.json) matched all 1,119,744 BF16 values byte for byte after conversion to FP32 against native `282514.0`, with zero backend fallbacks. Earlier job `283198` exited at the storage check before any compute step. The replay leaves continuous end-to-end inference and language model scores unverified. L1 is unchanged.

## Continuous image question answering

Native `282514.0` and [candidate](https://github.com/King-Wood-Shen/jittor/commit/1c5326234abce6d0443cbf0e8df75a52126fcaae) `283400.0` each called the original `_infer_image` on one RTX 4090. The candidate used cuBLAS 12.4.5.8 and cuDNN 9.19 and ran continuously from the image with zero backend fallbacks. Both steps exited successfully. LMDeploy reported pending asynchronous tasks at shutdown.

The [stepwise comparison](g-astra2-qwen2-vl-continuous-20261221.json) covers 754 prompt IDs and 76 full vocabulary rows. Image inputs, final vision features, input IDs at each step, all row argmax IDs and the final answer matched. Of 11,547,136 scores, 8,810,940 differed with a maximum absolute difference of 0.25. The original L1 result stands. L2 remains open.

## First language block

Native step 283538.0 and candidate step 283551.0 each used one RTX 4090. Both reconstructed 754 input positions including 729 image features. Input and parameter hashes matched. The isolated probe supplied Triton 3.1 compilation attributes after checking 16-byte alignment of input, weight and output pointers. The default bridge differed at one RMSNorm value and eight QKV values. The aligned replay matched both arrays bit for bit. [Array hashes and differences](g-astra2-qwen-language-20261221.json) cover this layer only.

In continuous Swift `_infer_image` calls on one RTX 4090 per step, native `282514.0` and candidate `283400.0` matched image inputs, input IDs, all 76 argmax IDs and the response. The final visual features differed at 0 positions. With absolute and relative tolerances of 0.01, 3,077,918 of 11,547,136 scores exceeded tolerance. This comparison covers the helper only. L1 remains unchanged. [JSON](g-astra2-qwen-vl-scores-20261221.json)

## Continuous decoding comparison

Step `286501.0` supplied 16-byte alignment attributes to both RMSNorm kernels and checked the selected pointers before each launch on one RTX 4090. All 1,119,744 visual feature values and the first vocabulary row matched native `282514.0` in continuous inference. The first out-of-tolerance score occurred in the second row. Of 6,685,184 scores across 44 rows with matching inputs, 1,476,619 exceeded tolerance. The argmax token differed in row 44 and the reply changed. This probe covers only the Swift `_infer_image` helper. L1 remains unchanged. [JSON](g-astra2-qwen-vl-decode-20261221.json)

## CUDA L2 for both routes on the fixed image

The original L1 receipts cover the unchanged reply equality assertion. Separate calls to the upstream helpers used the original arguments and one RTX 4090 per step. Native and candidate steps were `282514.0` and `286885.0` for Swift, and `286908.0` and `286910.0` for pipeline. The image input, visual features and complete contexts matched within each pair. Swift used 754 input IDs and pipeline used 754. Each route produced 76 rows of 151,936 scores. All 23,094,272 finite scores matched byte for byte after conversion to FP32. All four replies agreed. Both candidate runs recorded zero fallbacks.

The candidate used [Jittor 1c5326234](https://github.com/King-Wood-Shen/jittor/commit/1c5326234abce6d0443cbf0e8df75a52126fcaae) with process-local Triton 3.1 settings. Paged attention used four warps and two stages. The reduction specialized both unit inner strides as constants. Launch checks verified declared pointer alignment and stride divisibility. Kernel bodies stayed unchanged. Native Swift capture `286845.0` reproduced the first three score rows and matched the candidate at all 838 tensor checkpoints byte for byte. Both eight and sixteen warps exceeded tolerance. [Route summaries and controls](g-astra2-qwen-vl-paged-20261221.json) cover single requests under these settings. Default autotuning remains unverified.

## Swift latency exceeded the L4 limit

Step `286945.0` used the same RTX 4090 on cscg-qh06 for both backends. Each reused a loaded engine for two warmups and five timed calls to the upstream `_infer_image`, with CUDA synchronization before and after each call. All 14 replies matched the reference. The four-warp candidate recorded zero fallbacks.

Native / candidate median latency was 1.444969 / 7.864574 s. The ratio of 5.442729 exceeded the limit of 3. Device memory sampled every 20 ms over each process peaked at 14,072 / 13,824 MiB, a ratio of 0.982376 against a limit of 2. [Measurements](g-astra2-qwen2-vl-latency-20261221.json) cover this request only. L4 failed.
