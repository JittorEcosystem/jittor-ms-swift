# Janus-Pro-1B interactive image input

`tests/test_align/test_template/test_gene.py::test_deepseek_janus_pro_gene` · [083b8b716](https://github.com/King-Wood-Shen/jittor/commit/083b8b71634227671d3f375f8284a753a0362a2e) · [JSON](f-astra3-janus-profile-20261218.json)

Native 275389.0 and Jittor 275928.0 each used one RTX 4090 with eight model files and the original OCR image verified. The prompt below, image path and exit command were supplied to the unchanged ff512877 interactive entry point. Both returned “语音” and each JUnit report recorded one pass. Jittor peaked at 4700 MiB sampled on qh06 with zero fallbacks.

Step 275784.0 captured a worker exception when the tensor resize path read shape on a PIL image. This configuration retains meta checkpoint handling and dispatches PIL resize to Pillow. Pixel and CUDA tensor checks passed in 275830.0 before a compilation timeout. Step 275928.0 reused the extension cache. The original test has no answer assertion. This checks interactive image input only. OCR correctness, image generation, numerical parity and performance remain unverified.

`<image>Read only the first heading in this image.`
