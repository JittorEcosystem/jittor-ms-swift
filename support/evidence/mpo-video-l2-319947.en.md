# InternVL2_5-1B-MPO · CUDA L2 · 319947.0

`tests/test_align/test_template/test_video.py::test_internvl2_5_mpo` · [L1](f-astra3-internvl25-mpo-video-profile-20261219.en.md) · [JSON](mpo-video-l2-319947.json)

Both runs used one RTX 4090 on qh13. The native phase of 306550.0 completed before the old candidate failed to find a CUDA compiler. The step exited with code 1. Only the native output was reused. Step 319947.0 took 894 seconds, executed the original inference request and assertion, and recorded zero fallbacks.

Both sides verified the same video, 20 snapshot files and 637 parameter tensors. The 71 generated tokens and response matched. All 71 × 151,674 scores were finite and identical. Maximum absolute error was zero with absolute and relative tolerances of 0.01.

Step 319771.0 had 4,167,744 scores outside tolerance. Steps 319853.0 and 319892.0 checked 192 decode inputs. Step 319947.0 used a separate CUDA softmax for 14-head BF16 inputs with ordered FP32 reduction across 24 prefill and 1,680 decode calls. L2 applies only to this profile. Original pytest functional records and pinned counts are unchanged. Performance remains unverified.
