# Group A: complete-stage audit of the beta3 SDAR aggregation original

Only`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`is covered. No new GPU job or replay of accepted originals.

Original three-modeL1/L2are reused from253799.0:independent Native/Jittor original assertions pass,same frozen4×6float32inputs,three losses/12metrics maximum difference0,existingatol=rtol=1e-5unchanged. Inputs/loss require no gradients; no optimizer,trajectory or checkpoint,L3inapplicable.

Retain accepted beta3two-seq-mode performance:Native242582.0/.1againstJittor246730.0,on oneRTX4090,20warmups/20synchronized measurements,latency2.1193/2.1823≤3,peak0.6435/0.6435≤2. This preserves only the two declared representative workloads,without arbitrary input/parameter performance claims. The old mean comparator passes; the sum quality gap is solely the post-timing CPUfloat32gradient-norm mismatch.

Subsequent256155.0saved all131072actual student gradients and masks,byte-identical across backends. This independent audit differentiates the original detached-gate constant-input formula:`dL/dstudent=-sigmoid(3*(teacher-student))*mask/64`,usingFP64for the reference. Actual tensors and production computation remain originalfloat32.

| Full-value quality check | Result |
|---|---|
| Existing elementwise tolerance | atol1e-4,rtol1e-5,not relaxed |
| Actual cross-backend gradient maxdiff | 0,all131072values byte-identical |
| Maxabs against independent analytic reference | 3.5918668039869317e-10 |
| Actual valid/masked elements | 98304/32768,masked gradients all zero |
| Teacher gradient | RecordedNone/zero |
| FP64norm from actual arrays | Both3.764987354630484 |

Legacy CPUfloat32norms are Native3.7651803493499756/Jittor3.764986038208008,different reductions of the same actual array. **The old norm assertion remains FAIL;256155and its numericStep remainFAILED/1:0. The diagnostic is not relabeled as a passing official execution.** This independent full-value review closes the quality gap when combined with accepted originals and performance. Old comparator,original assertions,tolerances and production math remain unchanged; no newL4measurement or extrapolation.

One complete-node grant moves AcompleteCUDA **41→42**,remaining **67→66**,without duplicatingL1–L4level counts. Acceptance stays within recorded source/device/stage scopes; defaults and the full library remain incomplete. [Machine audit,stage provenance and hashes](a-sdar-modes-complete-20261212.json). Raw arrays,logs and caches remain outside the repository.
