# DocOwl2 configuration check

`tests/test_align/test_template/test_vision.py::test_doc_owl2` · [9796c1199](https://github.com/King-Wood-Shen/jittor/commit/9796c1199d4af4b35b43f869e48180b675af51b6) · [JSON](f-astra3-docowl2-attention-profile-20261219.json) · [Swift 1b4c728ec](https://github.com/King-Wood-Shen/ms-swift/commit/1b4c728ecb9b69f715ef6e85f57a1df307c2981a)

Native step 278338.0 and Jittor step 278567.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 20,462 MiB with zero fallbacks.

The loader uses AutoTokenizer and the original DocProcessor. Full six-page attention ran out of memory in 277041.0. Batching the whole tower failed equivalence in 278322.0. With `DOCOWL2_VISION_BATCH_SIZE=4`, only attention scores, softmax and the product with V use crop batches in the 24 vision layers. Projections retain the full batch. In 278327.0 the maximum absolute difference was zero for both vision and compressor outputs across 13 crops of page one. In 278510.0 pixel and position hashes matched for all 78 crops across six pages. Jittor loads the [einops adapter](https://github.com/King-Wood-Shen/jittor/commit/c83a849532d834a80c28878cb186b827643224ad). Model files, weights and both original assertions are unchanged.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 scoped profile

Text-only turn followed by the full 450-character assertion on six pages with vision attention in groups of four crops. The test is pinned to ff512877. Native Swift used 1b4c728e and the candidate used 1b4c728e. Only `model/models/mplug.py` differed among the 532 recorded candidate files. [Paired checks](vision-loader-pairs-20261231.json) record file digests and receipts. Count the adapted configuration once. Earlier failures remain recorded. This result makes no claim for the unmodified loader, model L2, training or performance.
