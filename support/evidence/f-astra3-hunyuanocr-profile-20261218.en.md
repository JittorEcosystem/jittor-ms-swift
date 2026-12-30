# HunyuanOCR repaired configuration

`tests/test_align/test_template/test_vision.py::test_hunyuan_ocr` · `Tencent-Hunyuan/HunyuanOCR` · [ea0f1ac21](https://github.com/King-Wood-Shen/jittor/commit/ea0f1ac21a91a469cf8a023b9df1e918c4924750)

Step 275349.0 raised TypeError when bilinear interpolation treated a pair of scale factors as one integer. The fix preserves separate height and width sampling scales for 4D input. Step 275392.0 supplied the reference. Step 275397.0 passed 18 forward and gradient tensor comparisons and six regression tests before the official run timed out. Step 275444.0 completed the official test separately.

Native Step 275348.0 and Jittor Step 275444.0 (cscg-qh06, 4632 MiB) each used one RTX 4090 and verified 10 model files. Both passed the original ff512877 assertion comparing default and Jinja replies within each backend. Memory is the sampled peak. Jittor recorded zero fallbacks. This separate functional check leaves pinned, numerical and performance counts unchanged. See the [device and file receipts](f-astra3-hunyuanocr-profile-20261218.json).
