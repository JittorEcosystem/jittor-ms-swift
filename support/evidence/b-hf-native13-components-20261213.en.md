# CUDA13 runtime component stages and limits

Pinned upstream: `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; node: `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf`. This batch records only actual-input components and device admission. Group B's 131-item scope, denominator, official L1–L4 counts and complete-node counts are unchanged. Previously published consistency L1 reuses `259309.5`; whole-model L2, default installation and complete-node acceptance remain open.

The private source tree `15a4e2fb8ce58c7429d75b57513870b40e50aa15` is based on core commit `bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721`. The actual core SHA256 is `58cccf0c63786d5af17c6b87aae0bb5ab4601ae234585f162512575af7074f11`. This tree is not an installable release commit. The CUDA compiler is 13.0.88 and the actual architecture is SM89. Old and new sources, cores and library stacks remain separate; old C617/79b6 FA2 or fixed-embedding encoder results do not certify this new tree.

| Applicable stage | Actual Step | Result |
|---|---|---|
| New-core device admission | 260853.0, 260866.0 | Each allocates one RTX 4090; actual architectures `[89]`, with SM89 cubin and compute89 PTX compile flags, loading the new core. |
| Actual projector LayerNorm4096 | 260853.3 | Original BF16 `[5,256,4096]`, epsilon `1e-5` and actual affine weights; both repeats are bitwise Native, with zero differing elements and maximum error zero. |
| Final Linear on fixed Native input | 260853.3 | Original BF16 input and weights; both repeats differ at 309165 elements, maximum error `.015625`, with zero elements outside original `atol=.01, rtol=.01`. Repeats are bitwise stable, but not bitwise Native. |
| Patch Conv on original pixels | 260866.1 | Original BF16 `[5,3,448,448]`, weight `[1024,3,14,14]`, stride14 and bias; both repeats differ at 1051 elements, maximum error `.0078125`, with zero outside original tolerance. Module and functional outputs are bitwise equal; actual cuDNN version is 92000. |
| Actual first-layer attention | 260874.0 | Fresh CUDA13 FA2 and the same new core; Norm0 and all nine Q/K/V, SDPA, full/manual attention and fixed-Native-operand projection arrays are bitwise Native. Stable repeats, four FA2 hits, no misses and one core mapping. |

All three completed component jobs are `COMPLETED 0:0`. Each component stage uses one RTX 4090, actual device `cuda:0`, with zero fallbacks. Actual input and weight values are checked by GPU readback. Public default routes and original dtype, shapes, configuration, assertions and tolerance are retained, without runtime function overrides. Native references reuse `259949.1`, `260056.1`, `258898.1`, `259020.1` and `259653.1`; passed Native stages were not rerun.

All 43 files / 141,356,781 bytes across three completed-component archives were independently SHA256-reverified on the server. Small receipts were additionally checked locally. Raw tensors, compilation caches and logs remain outside this repository. See [structured evidence](b-hf-native13-components-20261213.json).

First-layer attention acceptance covers only actual BF16 `[5,16,1025,64]`, original strides, scale `.125`, dropout0 and noncausal forward. Freshly compiled CUDA13 extensions are connected through a verified external loader; this does not establish default installation. Other compiled configurations and gradients remain device-unverified, as do the new-tree full 24-layer encoder and original-pixel path.

The subsequent full-vision attempt `260877.0` (one RTX 4090) fails during model construction: original `patch_size=[14,14]` reaches the `kernel_size <= 0` check in `python/jittor/nn/modules/convolution.py:101`, raising a list/int comparison `TypeError`. Full-vision numerical execution has not started, so this is neither a numerical pass nor a numerical failure. It does not invalidate the actual component results above. The original configuration is retained; construction compatibility repair and affected-scope retesting remain separate work.

These component stages do not grant L2 acceptance to the complete projector, vision tower, original-pixels-to-final-model path, logits or generated sequences. The source baseline and LT implementation also changed, so changed bit differences cannot be attributed to CUDA13 or a math library as a single variable. This record does not claim that all actual kernels use strict math. There is no L4 acceptance in this batch; timing is scheduling-only. Whole-model numerical acceptance, an installable core release and default installation remain separate outstanding requirements.
