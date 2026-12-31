# Qwen2.5-VL-3B image question answering · configured CUDA L1/L2

## CUDA acceptance v2 · official test scope

Accepted for the documented configurations. L1 retains the original pytest assertion that both routes return identical replies. L2 uses the independent native comparisons and four-warp route captures below. Both entry points produced the same reply digest. Each stage retains its own template and runtime versions. The later captures were separate from pytest. L3 does not apply to inference without training or state restoration. The test sets no speed requirement, and we claim no speedup or memory savings. L4 is therefore outside the acceptance criteria. The separate timing check below still failed. Default autotuning remains unverified.

`tests/test_align/test_lmdeploy_vlm.py::test_qwen2_5_vl` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`Qwen/Qwen2.5-VL-3B-Instruct` · ModelScope `1b5a7674d40a0ac9acef541a46fed12d710bd36b` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `275959.0` | qh04 · 1 × RTX 4090 | 20.668 | `3b262b4c62b657d69935860ffb3b4689b3d9c17df537884b002a3c4cd4b4e1c1` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/1c765d63aebb24db79947283b78e54d9abbabbcd) · `276120.0` | qh04 · 1 × RTX 4090 | 530.944 | `0d0be531a2cfb0ad8505d2a2db33b0bf7a023d357aed808927f8a13eda466d81` |

Each environment passed one test with zero failures, errors or skips. The unchanged test ran Swift before the LMDeploy pipeline with the original image, prompt, 64-token limit and exact reply equality assertion. Pytest setup supplied the three Swift names imported at script entry. Both runs checked 15 model file digests and used the LMDeploy 0.7.3 PyTorch engine in eager mode with Transformers 4.56.2. This version exceeds the engine's advertised range. Both runs emitted four pending-task warnings at teardown.

Candidate `275963.0` mixed CPU and CUDA storage when concatenating window boundaries in unique_consecutive. Step `276051.0` reproduced the old failure on the same GPU and passed the index regression with personal fix `1c765d63a`, which places temporaries with the input. Replies still diverged after 60 matching characters. Native retained automatic template selection. The final candidate selected the existing qwen template instead of qwen2d5 for this model only. This removed an extra identity sentence and produced an exact match to the model's own rendered template.

Jittor supplied the Torch interface and Triton 3.1 CUDA bridge. The private setup avoided graph pools in eager mode and propagated producer exceptions. Both vision forwards used Jittor BF16 inputs [2916,1176] and outputs [729,2048] on cuda:0. The trace recorded 130 model forward returns. All 532 source digests stayed unchanged. Fallback counters were zero before, after and at both vision observations. Sampled memory peaked at 22170 MiB native and 21708 MiB candidate.

Only within-environment reply equality was verified. Cross-framework numerical parity, quality, performance and default setup remain unverified. Execution receipt SHA-256 `88f87e1b23704fd6c2373942784a03ec3d837a577db7406b43656ab78831fa38`, vision trace SHA-256 `77acc266a3b13d703a36fc58b13edc37afa08c7cb2d7a3cea16a4ff73cc0228d`.

## Segmented vision comparison

Native `283107.0` and candidate `283111.0` matched at seven checkpoints in the second half of block 1. On one RTX 4090, Jittor step `283298.0` used that native block output and verified rotary embeddings to replay blocks 2 through 32 and the merger. Triton 3.1 compiled RMSNorm with the observed 16-byte pointer alignment. Blocks 8, 16, 24 and 32 used full attention. The other replayed blocks used 49 windows each.

The [feature comparison](g-astra2-qwen-vision-20261221.json) matched all 1,492,992 BF16 values byte for byte after conversion to FP32 against native `282539.0`, with zero backend fallbacks. Earlier job `283198` exited at the storage check before any compute step. The replay leaves continuous end-to-end inference and language model scores unverified. L1 is unchanged.

## First language block

Native step 283538.0 and candidate step 283551.0 each used one RTX 4090. Both reconstructed 754 input positions including 729 image features. Input and parameter hashes matched. The isolated probe supplied Triton 3.1 compilation attributes after checking 16-byte alignment of input, weight and output pointers. Both candidate runs matched native RMSNorm and QKV. [Array hashes and differences](g-astra2-qwen-language-20261221.json) cover this layer only.

In continuous Swift `_infer_image` calls on one RTX 4090 per step, native `282539.0` and candidate `286090.0` matched image inputs, input IDs, all 65 argmax IDs and the response. The final visual features differed at 1,386,036 positions. With absolute and relative tolerances of 0.01, 4,972,256 of 9,875,840 scores exceeded tolerance. This comparison covers the helper only. L1 remains unchanged. [JSON](g-astra2-qwen-vl-scores-20261221.json)

## Continuous decoding comparison

Step `286500.0` supplied 16-byte alignment attributes to both RMSNorm kernels and checked the selected pointers before each launch on one RTX 4090. All 1,492,992 visual feature values and the first two vocabulary rows matched native `282539.0` in continuous inference. The first out-of-tolerance score occurred in the third row. Of 6,989,056 scores across 46 rows with matching inputs, 2,429,352 exceeded tolerance. The argmax token differed in row 46 and the reply changed. Disabling automatic graph replay in `286605.0` or adding pointer alignment attributes for paged attention in `286815.0` produced the same 65-step trace digest as `286500.0`. This probe covers only the Swift `_infer_image` helper. L1 remains unchanged. [JSON](g-astra2-qwen-vl-decode-20261221.json)

## CUDA L2 for both routes on the fixed image

The original L1 receipts cover the unchanged reply equality assertion. Separate calls to the upstream helpers used the original arguments and one RTX 4090 per step. Native and candidate steps were `282539.0` and `286892.0` for Swift, and `286907.0` and `286912.0` for pipeline. The image input, visual features and complete contexts matched within each pair. Swift used 754 input IDs and pipeline used 764. Each route produced 65 rows of 151,936 scores. All 19,751,680 finite scores matched byte for byte after conversion to FP32. All four replies agreed. Both candidate runs recorded zero fallbacks.

The candidate used [Jittor 1c5326234](https://github.com/King-Wood-Shen/jittor/commit/1c5326234abce6d0443cbf0e8df75a52126fcaae) with process-local Triton 3.1 settings. Paged attention used four warps and two stages. The reduction specialized both unit inner strides as constants. Launch checks verified declared pointer alignment and stride divisibility. Kernel bodies stayed unchanged. Native Swift capture `286858.0` reproduced the first three score rows and matched the candidate at all 1078 tensor checkpoints byte for byte. Both eight and sixteen warps exceeded tolerance. [Route summaries and controls](g-astra2-qwen-vl-paged-20261221.json) cover single requests under these settings. Default autotuning remains unverified.

The earlier candidate template in `286903.0` omitted the identity statement and used ten fewer IDs. The pipeline comparison uses the LMDeploy default template. Swift retains the model template.

## Swift latency exceeded the L4 limit

Step `286997.0` used the same RTX 4090 on cscg-qh07 for both backends. Each reused a loaded engine for two warmups and five timed calls to the upstream `_infer_image`, with CUDA synchronization before and after each call. All 14 replies matched the reference. The four-warp candidate recorded zero fallbacks.

Native / candidate median latency was 1.537574 / 8.894936 s. The ratio of 5.785046 exceeded the limit of 3. Device memory sampled every 20 ms over each process peaked at 14,612 / 14,468 MiB, a ratio of 0.990145 against a limit of 2. [Measurements](g-astra2-qwen2-5-vl-latency-20261221.json) cover this request only. L4 failed.
