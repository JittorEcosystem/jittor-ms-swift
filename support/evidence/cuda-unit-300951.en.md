# deepseek-ai/DeepSeek-OCR · CUDA L1 · 2026-12-24

[`tests/test_align/test_vllm_vlm.py::test_deepseek_ocr`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

The adapter serialized contiguous tensors as bytes to avoid interpreting a dtype as a shape.

One RTX 4090 ran the original test in Step `300951.0` (exit 0). JUnit recorded one pass, no failures, errors or skips. The worker reported 3,336,106,240 parameters as Jittor Vars on cuda:0. Parent and worker fallback counts were zero. This verifies execution in the recorded environment only. Numerical parity and performance remain unverified.

- Model revision `99e7e2063f5efd86e50e69c41d37f53b1438caad`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- JUnit SHA256 `055020bc8a3d3f69a142057c5db76fe3847b43bcd9714b587b2914d3d9be7d5d`
- Receipt SHA256 `2d95e315bb75476742cd3390d65db85b1bc0558efe53b41947ee8e5848767dfc`
- Worker evidence SHA256 `0af18c8689ce69beefd429c1d55ae63265b8c3bf66bc4ef29c27a655d35c6579`

## Native comparison on 2026-12-30

Step `318831.0` passed on one RTX 4090 on qh04 with PyTorch 2.13, vLLM 0.29.0 and Transformers 5.13.0. Both runs used the revision and image above. The test prints the response without asserting its content. The native run reached the 64-token limit.

The Jittor log retained text only. Encoding it without special tokens yielded 64 IDs. Both sequences decoded back to their recorded text, and encoding the native text reproduced all 64 recorded IDs. The first 20 IDs matched. At position 21 the native ID was 7539 and the re-encoded Jittor ID was 94995. This comparison establishes a difference in the replies. It cannot identify the first differing logit. The result remains L1.

- Tokenizer SHA256 `a02f8fd5228c90256bb4f6554c34a579d48f909e5beb232dc4afad870b55a8b4`
- Native JUnit SHA256 `92e640c93de71797054a3a838ee95fe5588a7d6aae6563e79dedeef4c61f7374`
- Native receipt SHA256 `e510ff046f6d67153cb9883062317de54b8d5794dfdd0a3c79d1143f42a994cf`
- Native worker evidence SHA256 `c576de76c62eeab86e68b12a533410ce4c39a0b659d045394c01643aa253d32c`
- Native generation trace SHA256 `f492e1a604cc2701a62e06ec706d5584b846790d5e961cfd2953f39760e632e0`

## CUDA v2 scoped profile

The test prints a caption for a cat image. Both replies described a blue-eyed kitten and differed in wording. The test does not evaluate document recognition. [Paired receipts](deepseek-vllm-pairs-318896.json) verify the single GPU per run, model revision, shared image and zero candidate fallback. Count the original test once with existing L1 credit. No model L2, training or performance credit.
