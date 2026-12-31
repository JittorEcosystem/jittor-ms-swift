# Qwen2.5-VL-7B-Instruct configuration check

`tests/test_align/test_template/test_vision.py::test_qwen2_5_vl_batch_infer` · [ca001c0ae](https://github.com/King-Wood-Shen/jittor/commit/ca001c0aef5e4bf7e020fa98b12df49688cc23ab) · [JSON](f-astra3-qwen25-vl-batch-profile-20261219.json) · [Swift 2b5f53775](https://github.com/King-Wood-Shen/ms-swift/commit/2b5f5377583d48cd8580440977b1e872b612654d)

Native step 277556.0 and Jittor step 277951.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.51.3. Sampled Jittor memory peaked at 22,578 MiB with zero fallbacks.

Video responses disagreed on the original source in 276059.0. Diagnostic run 277437.0 found grid intervals of 1.08 and 1 seconds. Both backends enabled QWEN25_VL_PROCESSOR_FPS=true with 2b5f53775 to use the processor frame rate when sampling options are absent. Native execution retained read-only position tracing. Jittor ca001c0ae fixes placement for concatenation and unique_consecutive, tensor repeat counts and in-place bitwise OR. Optional FlashAttention was disabled. On each backend the two Swift batch replies matched direct model generation for the image and video as asserted. Across backends the 90 generated video tokens matched, while image generation diverged at token 59.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 scoped profile

Processor frame rate on both sides. Each image and video batch matched direct generation on its backend. Image descriptions differed across backends. The test is pinned to ff512877. Native Swift used 2b5f5377 and the candidate used 2b5f5377. Only `template/templates/qwen.py` differed among the 532 recorded candidate files. [Paired checks](vision-loader-pairs-20261231.json) record file digests and receipts. Count the adapted configuration once. Earlier failures remain recorded. This result makes no claim for the unmodified template, model L2, training or performance.
