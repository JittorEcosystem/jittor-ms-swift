# SDAR beta5/beta1: paired single-GPU L4 on one source version

`256106.0` used one RTX 4090 on qh04; both Job and numeric Step are `COMPLETED / 0:0`. Independent Native/Jittor processes ran sequentially in one allocation, with the single CUDA device verified by driver UUID. Swift is ff512877, inspected advantage source SHA is 2661cc49, and candidate Core is 20a684b. Earlier optimized-source 5bc4c2/7ba897 L4 remains separate.

| Exact node (under `tests/train/test_sdar_loss.py`) | Native median(ms) | Jittor median(ms) | Latency ratio | Peak allocated ratio |
|---|---:|---:|---:|---:|
| `test_matches_reference_default_beta`, beta5 | 0.521821 | 1.404786 | 2.692082 | 0.643540 |
| `test_matches_reference_other_beta`, beta1 | 0.456282 | 1.252708 | 2.745467 | 0.643540 |

Both meet the frozen limits of latency<=3x and peak allocation<=2x. Native/Jittor peaks are7342592/4725248bytes. The original64x2048,1536active tokens per sample,float32,token-mean,20warmup and20synchronized measurements remain unchanged, without model or dataset downloads.

The unchanged comparator passes loss, four actual metrics and student-gradient first16/sum/norm at atol=1e-4,rtol=1e-5. Teacher gradients are absent and candidate fallback is0. Raw timing medians, ratios and numerical checks were independently recomputed. The benchmark, comparator and tolerances were not modified.

This closes only the same-version bounded L4 gaps under these two contracts. Existing small-input L1/L2 are reused within their retained scopes; no replay, new complete-node count or aggregate level increment. No complete-gradient observer, default-installation or full-library certification is added. Job walltime9:08 includes preparation and compilation and is for scheduling only.

The inherited report field `jittor_token_mean_branch_selected` is an environment-derived label, not proof that the historical optimization ran. Both inspected sources are original2661; that field does not broaden acceptance. Raw logs, reports and caches remain outside the repository.

[Machine-readable results and retained-file SHA256](a-sdar-current-paired-l4-20261211.json).
