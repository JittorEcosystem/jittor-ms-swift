# mPLUG-Owl3-7B-241101 configuration check

`tests/test_align/test_template/test_vision.py::test_mplug_owl3` · [4733c06b5](https://github.com/King-Wood-Shen/jittor/commit/4733c06b507736ba33283720499ba4fccd2560de) · [JSON](f-astra3-mplug-owl3-profile-20261219.json) · [Swift d625cda33](https://github.com/King-Wood-Shen/ms-swift/commit/d625cda337423f97c569a2fe964f42344dd4a6ea)

Native step 276839.0 and Jittor step 277572.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot, media files and Transformers 4.46.3. Sampled Jittor memory peaked at 16,984 MiB with zero fallbacks.

Native used ff512877. Jittor used d625cda33 to handle an uninitialized forward hook table, the box area and PIL resize implementations in 4733c06b5, and CUDA SDPA. External einops rejected Jittor Var during tiling in 277453.0. An explicitly loaded [adapter](https://github.com/King-Wood-Shen/jittor/commit/4d776348493f1b5c1263430575d1fc4553d7c43a) registered the bundled backend. CUDA tiling and repetition checks passed. Both default and Jinja templates handled the greeting and cat image, passing the original reply equality assertion.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

## CUDA v2 scoped profile

Candidate handles an absent hook table. Both templates matched on the 10-character reply. The test is pinned to ff512877. Native Swift used ff512877 and the candidate used d625cda3. Only `model/models/mplug.py` differed among the 532 recorded candidate files. [Paired checks](vision-loader-pairs-20261231.json) record file digests and receipts. Count the adapted configuration once. Earlier failures remain recorded. This result makes no claim for the unmodified loader, model L2, training or performance.
