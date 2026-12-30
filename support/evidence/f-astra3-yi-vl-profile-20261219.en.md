# Yi-VL-6B configuration check

`tests/test_align/test_template/test_vision.py::test_yi_vl` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-yi-vl-profile-20261219.json) · [Swift dc3048aa9](https://github.com/King-Wood-Shen/ms-swift/commit/dc3048aa933f9471e1fa0881460574c3bfcf5341)

Native step 276962.0 and Jittor step 277438.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.48.3. Sampled Jittor memory peaked at 13,674 MiB with zero fallbacks.

Native step 276924.0 failed when the loader received model_kwargs. Both runs used dc3048aa9 to accept and forward that argument with Yi pinned at f73194cc16. After repeated FlashAttention compilation timeouts, Jittor used CUDA SDPA with the optional extension disabled. The default template handled a greeting followed by a cat image with the conversation history. Both generated texts matched across backends, including repeated wording in the image reply. The official test has no text assertion and does not invoke Jinja.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.
