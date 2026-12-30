# Janus-Pro-1B interactive image input

`tests/test_align/test_template/test_gene.py::test_deepseek_janus_pro_gene` · [083b8b716](https://github.com/King-Wood-Shen/jittor/commit/083b8b71634227671d3f375f8284a753a0362a2e) · [JSON](f-astra3-janus-profile-20261218.json)

Native 275389.0 and Jittor 275928.0 each used one RTX 4090 with eight model files and the original OCR image verified. The prompt below, image path and exit command were supplied to the unchanged ff512877 interactive entry point. Both returned “语音” and each JUnit report recorded one pass. Jittor peaked at 4700 MiB sampled on qh06 with zero fallbacks.

Step 275784.0 captured a worker exception when the tensor resize path read shape on a PIL image. This configuration retains meta checkpoint handling and dispatches PIL resize to Pillow. Pixel and CUDA tensor checks passed in 275830.0 before a compilation timeout. Step 275928.0 reused the extension cache. The original test has no answer assertion. This checks interactive image input only. OCR correctness, image generation, numerical parity and performance remain unverified.

`<image>Read only the first heading in this image.`

## Image question score check

One RTX 4090 per step. Native 316432.0 supplied both rows. Candidate 316437.0 timed out after saving row one. Candidate 316591.0 verified that row exactly while rebuilding context and saved row two with zero fallbacks. All four hashes matched the archived 306514.0 and 306557.0 scores. The original pytest runs were reused.

Both runs selected 39453 and 100001. With native values as reference, 0 and 41 of 102,400 scores per row exceeded the combined absolute and relative tolerance of 0.01 in FP64. The maximum absolute error was 0.5. FP32 comparison flags three additional boundary cases because the allowed difference at 49 rounds just below 0.5. All 530 states on the image question path matched. The generation branch has 134 dtype differences and a parameter versus buffer registration difference. L2 and pinned acceptance remain open.

[Per-step evidence](janus-score-316591.json)
