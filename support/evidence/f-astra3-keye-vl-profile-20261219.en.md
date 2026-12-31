# Keye-VL-8B-Preview configuration check

`tests/test_align/test_template/test_vision.py::test_keye_vl` · [d4e37439c](https://github.com/King-Wood-Shen/jittor/commit/d4e37439c383c42aa25ce241eb411d9bb89cdb99) · [JSON](f-astra3-keye-vl-profile-20261219.json) · [Swift 3453a0de4](https://github.com/King-Wood-Shen/ms-swift/commit/3453a0de4f97dc034dafd99cdd2b47f2ad6cf21d)

Native step 277854.0 and Jittor step 277911.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.52.4. Sampled Jittor memory peaked at 18,492 MiB with zero fallbacks.

The memory guard stopped 277787.0 on the original source and 277816.0 on the first profile before allocating explicit two-image attention scores. Both backends used KEYE_VISION_SDPA=1 with 3453a0d to select SDPA for the vision tower after model loading. Jittor used lazy_execution=0 with optional FlashAttention disabled. In 277891.0 the two replies under lazy execution differed from character 124. All four input token sequences matched in this verification. Swift and Jinja produced identical replies within each backend as required by the original assertion. Wording differed across frameworks.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 scoped profile

Two images with vision SDPA. Both backends matched Swift to Jinja and distinguished the kitten from the sheep with different wording. The test is pinned to ff512877. Native Swift used 3453a0de and the candidate used 3453a0de. Only `model/models/mllm.py` differed among the 532 recorded candidate files. [Paired checks](vision-loader-pairs-20261231.json) record file digests and receipts. Count the adapted configuration once. Earlier failures remain recorded. This result makes no claim for the unmodified loader, model L2, training or performance.
