# Phi-3.5-vision-instruct configuration check

`tests/test_align/test_template/test_vision.py::test_phi3_vision` · [507974bb1](https://github.com/King-Wood-Shen/jittor/commit/507974bb1b2920ff6788e7221dee438182b9d220) · [JSON](f-astra3-phi35-vision-profile-20261218.json)

Native step 276141.0 and Jittor step 276841.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 9,538 MiB with zero fallbacks.

The official test runs a text turn and an image follow-up with each of the default and Jinja templates, for four generations. It has no response equality assertion. The processor passes PIL images to torchvision. The original resize path accessed shape and padding accessed ndim. Step 276587.0 reproduced the padding failure. Pillow resize and constant padding passed the separate CUDA regression on 276688.0. The final run reused 64- and 96-wide FlashAttention kernels. Earlier failures and compilation timeouts are recorded.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 review

Both templates described a kitten without an equality assertion. Logged replies differed across backends. Count this profile once for the original test. Earlier records remain above. No model L2, training or performance credit. [Paired receipts and reply digests](vision-pairs-20261231.json)
