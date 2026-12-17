# B-group core repair release gates

Jittor core [PR #11](https://github.com/King-Wood-Shen/jittor/pull/11) is merged into `cuda` at `306c156731a322eb615ae4d14bf25deb701b2590`, tree `0b1cb9611b1b830f60a7677e7ea82219e942d517`. All 76 changed files read back from the target branch exactly match validated head `f55630769b2ee0f04939fd5efbcb2f55eea89294`. This records framework release gates only; B131 ownership and pinned Swift `ff512877` remain unchanged.

| Gate | Verified result | Scope |
|---|---|---|
| Normal Torch CPU smoke | 5,325 passed, 2,309 skipped, zero unexplained skips; completion accounts for all 7,634 collected cases, exit 0 | Final tree, unchanged before/after execution. Skips are not computational passes. |
| Native Jittor CPU smoke | Reuse 4,592 passed, 2,691 skipped, 5 xfailed | Tree `a83f3aa71b8f5bd24c32e08780e9097a129cee7a`; final delta only touches the Torch CLI and two Torch test files. |
| Required layout and structure | 1,588 passed, 6 skipped | Final tree, normal repository entries. |
| CLI, bootstrap and aliases | 86 passed, zero skips | Register the lazily imported file-backed `torch.distributed.run`; repeated installation, module identity and `python -m` checks remain. |
| CUDA core and affected contracts | Step `265251.0`, one RTX 4090; native Jittor 131 passed/10 skipped/2 xfailed, Torch 231 passed; device/convolution contracts 69 passed/zero skips | Tree `a83...`; final CLI/test-only delta does not change these calculation or device paths. This is not independent PyTorch full-model comparison. |
| Packages | Compat wheel/sdist rebuilt normally, contents audited, changed runtime bytes match source; core artifacts reused with an unchanged-content proof | Packaging only, not installed downstream CUDA acceptance. |

The core changes cover device/dtype metadata, deferred convolution benchmark ownership and typed 2D/3D keys, plus the existing BF16 Linear, LayerNorm, image and frontend repairs. Later FA2 no-fast-math/split-KV/causal specializations and the CUB CCCL3 repair are excluded and retain separate evidence and acceptance.

[Structured evidence](b-core-foundation-release-gates-20261215.json) records stages, source applicability, device, package and original-receipt digests. Raw logs/build assets stay outside the repository; historical failures remain failures. **No official L1/L2/L3/L4 or complete-node count increases, default dependency installation certification or stock-baseline promotion.** Existing HF3/HF3.5 private numerical contexts are not automatically replaced by the published core commit.
