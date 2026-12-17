# NoInit, CPU MT and CUDA Dropout source publication (2026-12-16)

[Core PR19](https://github.com/King-Wood-Shen/jittor/pull/19) merged into cuda at `ece4bfbc079a8f5e2b2c6b0b827ae1625b115234`, tree `8236269bea07f4d8023104756beb7d27c9161b0f`. All42 changed files were read back. Runtime bytes equal the frozen a38d CPU execution tree. Normal core/compat wheels and sdists and actual-base member comparisons pass: all24 new/changed runtime members match source, with no removed wheel members.

Publication is limited to public Torch constructor NoInit, explicit CPU MT/Fisher–Yates, and contiguous FP32 CUDA dropout repairs. Reuse268269.0 initialization336,269209.0 public CUDA32/original activation/gradient/RNG evidence, and269539.0 first-dropout original-model prefix, each on one GPU and within its own scope. Other dropout dtypes/layouts and Native Jittor defaults receive no additional numerical guarantee.

Both original whole-smoke FAILED results remain: Native1F/4631P and Torch21F/5392P. Real CPU probe/declaration metadata gaps pass. The adapter fixture only replaces a removed private-class dependency; all21 original test-method/assertion ASTs remain and execute successfully, with adapter production unchanged. No single all-green whole-smoke or generic CUDA numeric matrix is claimed. Fake fixture tests grant no Tensor/device credit.

Published source does not certify default installation or complete-model acceptance: downstream core/compat pins remain4b92e2e and recipe dependency versions are unchanged. Complete training, merge/export and candidate first-update acceptance remain missing. This batch adds zero complete official nodes, unique L1 or whole L2/L3/L4; previous passes retain their original scope.

[JSON](./b-lora-noinit-mt-dropout-core-published-20261216.json) · [Prefix](./b-lora-firstdropout-prefix-accepted-20261216.en.md)
