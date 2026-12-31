# dots.ocr repaired configuration

`tests/test_align/test_template/test_vision.py::test_dots_ocr` · `rednote-hilab/dots.ocr` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9)

The verified dots-studio/dots.ocr snapshot was c0111ce6b. Contiguous Q, K and V for variable-length attention still yielded different first tokens in 275670.0. Instrumented run 275777.0 passed despite differences in vision block outputs. The reported run disabled reduction fusion, set CUBLAS_WORKSPACE_CONFIG to `:4096:8` and used no capture hooks. The image, prompt, generation settings and assertion were unchanged. Native began with token 16844 and Jittor with 2. Text differed across backends.

Native Step 275359.0 and Jittor Step 275802.0 (cscg-qh06, 7002 MiB) each used one RTX 4090 and verified 16 model files. Both passed the original ff512877 assertion comparing default and Jinja replies within each backend. Memory is the sampled peak. Jittor recorded zero fallbacks. This separate functional check leaves pinned, numerical and performance counts unchanged. See the [device and file receipts](f-astra3-dots-ocr-profile-20261218.json).

## CUDA v2 review

[Four reply digests](dots-ocr-275802.json) match the logs and JUnit records. Native qh04 and candidate qh06 each used one RTX 4090. The test and all 532 Swift files matched ff512877 before and after the runs. Swift and Jinja matched within each backend using unmodified replies. Native returned 216 characters and the candidate returned 217. The candidate included an introduction heading. Spacing and endings differed. A separate content review removed the heading and whitespace and found a shared body prefix. Count the template assertion once for this profile. The cross-backend token and vision differences remain recorded. No model L2, training or performance credit.
