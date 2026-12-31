# GPT-OSS-20B MXFP4 · test_llm.py · CUDA L1

## CUDA v2 · scoped template acceptance

Native 313435.0 and candidate 313733.0 both satisfied the official identity assertion in the final message. The original JUnit records passed. Inputs, 460 state entries, all 128 generated IDs and replies matched with zero candidate fallbacks. Generation reached the original cap. Longer responses were not assessed.

Both runners checked score finiteness at every step. The additional numerical comparison still failed. This covers the template identity response only. It makes no claim about general MXFP4 quality, perplexity or other prompts. The test has no training, recovery or performance requirement. This adds functional credit only, with no numerical L2 pass.

## Earlier records

`tests/test_align/test_template/test_llm.py::test_gpt_oss` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py) · [d4e154f](https://github.com/JittorEcosystem/jittor-ms-swift/tree/d4e154fb087b34f22e92ef9b47eb4f32f9fd6fd2/tools/unit_cuda_mac2/mxfp4) · [JSON](a-gpt-oss-profile-313733.json)
Native 313435.0 took 65 seconds and Jittor 313733.0 took 690 seconds. Each ran on one RTX 4090 on qh04, using different devices. Both JUnit records passed. Candidate fallback count was zero.

The candidate waited for both MXFP4 data and scales before calling the upstream packer. It used FP32 rounding for YaRN initialization, read the shared-memory limit from the CUDA driver and followed Triton handling of a null architecture option.

All 460 state entries and 128 generated tokens matched. Across 128 matched prefixes, 9916611 of 25739264 scores exceeded absolute and relative tolerances of 0.01 starting at the first step. Maximum absolute difference was 4.859375. Only the repaired functional profile passed. L2 failed.
