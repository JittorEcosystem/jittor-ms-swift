# Keye-VL-1_5-8B configuration check

`tests/test_align/test_template/test_vision.py::test_keye_vl_1_5` · [d4e37439c](https://github.com/King-Wood-Shen/jittor/commit/d4e37439c383c42aa25ce241eb411d9bb89cdb99) · [JSON](f-astra3-keye-vl-15-image-profile-20261219.json) · [Swift 3453a0de4](https://github.com/King-Wood-Shen/ms-swift/commit/3453a0de4f97dc034dafd99cdd2b47f2ad6cf21d)

Native step 276045.0 and Jittor step 278096.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.52.4. Sampled Jittor memory peaked at 17,668 MiB with zero fallbacks.

Native used ff512877. The Jittor profile reused the Keye loader fix with `KEYE_VISION_SDPA=1` to select vision SDPA after loading. It used immediate execution with optional FlashAttention disabled. Both runs passed the original 200-character check for the single-image Swift template. The complete 636-character replies matched exactly and their SHA-256 digests are recorded.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 scoped profile

Candidate vision SDPA on one image. Both matched the required 200-character prefix. The test is pinned to ff512877. Native Swift used ff512877 and the candidate used 3453a0de. Only `model/models/mllm.py` differed among the 532 recorded candidate files. [Paired checks](vision-loader-pairs-20261231.json) record file digests and receipts. Count the adapted configuration once. Earlier failures remain recorded. This result makes no claim for the unmodified loader, model L2, training or performance.
