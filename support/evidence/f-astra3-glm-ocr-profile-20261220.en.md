# GLM-OCR · CUDA L1

`tests/test_align/test_template/test_vision.py::test_glm_ocr` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [PR #8021](https://github.com/modelscope/ms-swift/pull/8021) · [Jittor](https://github.com/King-Wood-Shen/jittor/commit/fe4720272f86d020f37cfa4b1204bccb90b36578) · [JSON](f-astra3-glm-ocr-profile-20261220.json)

Native 281890.0 and Jittor 282807.0 each used one RTX 4090 and passed the original assertion. Both used Transformers 5.1.0 with 8 verified files from `d59244b71518e9df91ac8437ccb34fce852c2c07` and the original image. The Jittor fallback counter started and ended at zero. This functional profile leaves the fixed baseline unchanged.

Step 281878.0 with Transformers 5.7.0 missed line breaks. The 5.1.0 comparison matched input IDs, pixels and shared vision checkpoints. Position inputs differed, the first language layer diverged and token choices split at generation step 29. The Jittor compatibility layer supplies the torch.types._dtype alias. We selected the package version by the upstream assertion date and verified it locally. Step 282561.0 exposed a missing torch._check_with. The frontend now checks booleans and evaluates error messages only on failure. Step 282667.0 exposed a placement mismatch when stacking position indices. The concatenation buffer now follows the explicit input backend. Step 282713.0 timed out after cold compilation. Step 282792.0 localized a remaining placement conflict to the torch.cat fast path. The corrected path passed the original test.

## CUDA v2 review

Both matched all 424 characters of the original assertion. Both launchers checked ff512877. Test digests matched before and after each run. Device probes saw the same single RTX 4090 within each step under both visibility settings. [Paired receipts](vision-version-pairs-20261231.json) link the image and model checks to the recorded replies. Count this configuration once. Earlier failures remain recorded. No model L2, training or performance credit.
