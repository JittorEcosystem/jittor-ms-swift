# Valley-Eagle-7B configuration check

`tests/test_align/test_template/test_vision.py::test_valley` · [d043d7ae3](https://github.com/King-Wood-Shen/jittor/commit/d043d7ae3c8a65c776ee024a3deae3e41a64449f) · [JSON](f-astra3-valley-image-profile-20261219.json)

Native step 277521.0 and Jittor step 277776.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.55.2. Sampled Jittor memory peaked at 18,618 MiB with zero fallbacks.

The image test used Valley 17e564db1 and the original cat image. Main, SigLIP and Qwen2-VL snapshot manifests matched across backends. After a transfer timeout, chunked staging preserved the original vision tower directory names. Step 277590.0 lacked DType in legacy attention annotations. The annotation check passed with d043d7ae3. Jittor disabled the optional FlashAttention extension. The default template produced matching greetings and image replies across backends. This test has no text assertion and does not invoke Jinja. The video node was not rerun.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.
