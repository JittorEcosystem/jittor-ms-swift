# PaddleOCR-VL-1.5 · CUDA L1

`tests/test_align/test_template/test_vision.py::test_paddle_ocr_1_5` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [PR #7979](https://github.com/modelscope/ms-swift/pull/7979) · [Jittor](https://github.com/King-Wood-Shen/jittor/commit/a69f97bcef23e5df27856bfb56b6ce4558ee1b4e) · [JSON](f-astra3-paddleocr-vl15-profile-20261220.json)

Native 281891.0 and Jittor 282659.0 each used one RTX 4090 and passed the original assertion. Both used Transformers 5.0.0 with 16 verified files from `3d448f6ee27cc953aa65182c70ef040ac5cdbdd3` and the original image. The Jittor fallback counter started and ended at zero. This functional profile leaves the fixed baseline unchanged.

Step 281877.0 with Transformers 5.7.0 added underline markup around PEFT. The 5.0.0 comparison matched input IDs, pixels and shared vision checkpoints. The position IDs differed, followed by the first language layer. At generation step 58 the selected token changed from 93980 to 1206. The Jittor compatibility layer supplies the torch.types._dtype alias. We selected the package version by the upstream assertion date and verified it locally. Step 282562.0 supplied tensor scalars for the positional grid. The frontend converts the scalar dimensions to integers before native interpolation.

## CUDA v2 review

Both matched all 453 characters of the original assertion. Both launchers checked ff512877. Test digests matched before and after each run. Device probes saw the same single RTX 4090 within each step under both visibility settings. [Paired receipts](vision-version-pairs-20261231.json) link the image and model checks to the recorded replies. Count this configuration once. Earlier failures remain recorded. No model L2, training or performance credit.
