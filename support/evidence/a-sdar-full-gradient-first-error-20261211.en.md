# SDAR seq-sum: first-error localization with complete gradients

The companion diagnostic for `tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference` ran as `256155.0` on qh04 with oneRTX4090. Original beta3,64x2048,float32,seq-mean-token-sum,20warmup and20measurements remain unchanged. Complete actual gradients and masks were saved read-only after timing.

**Job and numeric Step remain FAILED/1:0. This diagnostic adds no official pass.**

| Evidence | Result |
|---|---|
| Complete student gradient | All131072elements byte-identical; maximum absolute difference0 |
| Valid/masked positions | 98304/32768; masks byte-identical and all masked gradients0 |
| Original Native/Jittor float32 norms | 3.7651803493499756/3.764986038208008; original comparison fails |
| FP64 norm from saved arrays | Both3.764987354630484 |
| Native CPU replay | The same actual array exactly reproduces the saved Native float32 norm with1/4/8threads |

Both complete-gradient NPY files have SHA256 `ba5c0c767c6e5991cd4f41b88a4ae9813a5bcc88ec32fac6e30de62fa4334c47`. The unchanged original comparator fails its post-timing `student_grad_norm` assertion using math.isclose(abs_tol=1e-4,rel_tol=1e-5). FP64 diagnostics do not replace that verdict.

The newly captured gradients themselves are identical. The current failure is a difference between post-timing float32 norm reductions; it does not justify a SDAR loss/gradient math patch. Native CPU replay diagnoses postprocessing of this GPU workflow and is not a new official CPU test. NumPy/Torch FP64 reductions can differ by approximately1e-12 in their final digits; this does not change tolerances.

Historical full arrays for242582.0/246730.0 are not recovered; their norm failure and separate performance records remain. No L1/L2/L4 or complete-node count is added, nor default-installation certification. Handling this statistic in an acceptance contract requires a separate decision. Continue the next executable gap without repeating this completed capture.

[Machine-readable diagnosis, CPU replay and retained-file hashes](a-sdar-full-gradient-first-error-20261211.json). Raw arrays,reports and logs remain outside the repository.
