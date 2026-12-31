# paligemma2-3b-ft-docci-448 · CUDA L1

`tests/test_align/test_template/test_vision.py::test_paligemma2` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [PR #2742](https://github.com/modelscope/ms-swift/pull/2742) · [Jittor](https://github.com/King-Wood-Shen/jittor/commit/2d17831e2c0929b88297926e83b6c683bde31ea4) · [JSON](f-astra3-paligemma2-profile-20261220.json)

Native 281911.0 and Jittor 281915.0 each used one RTX 4090 and passed the original assertion. Both used Transformers 4.47.1 with 10 verified files from `0fedaaf81d7501030eba986368b569acfe6a157a` and the original image. The Jittor fallback counter started and ended at zero. This functional profile leaves the fixed baseline unchanged.

Step 281911.0 recorded a BF16 tie of 15.375 for tokens 578 and 56081 at step eight. The earlier 279055.0 run with Transformers 5.13.0 omitted part of the color description. We selected 4.47.1 based on the assertion change date and retained the original model, input and complete caption assertion. This is a locally verified profile. The upstream checks did not establish the exact environment.

## CUDA v2 review

Both matched all 275 characters of the original assertion. Both launchers checked ff512877. Test digests matched before and after each run. Device probes saw the same single RTX 4090 within each step under both visibility settings. [Paired receipts](vision-version-pairs-20261231.json) link the image and model checks to the recorded replies. Count this configuration once. Earlier failures remain recorded. No model L2, training or performance credit.
