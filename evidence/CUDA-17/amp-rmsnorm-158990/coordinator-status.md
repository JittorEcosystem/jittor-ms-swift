# CUDA-17 RMSNorm AMP regression status

Code was published to the personal CUDA branch at `5776eca61896fcb26bb4a2bce65310f06e289c6c`. The focused tests ran on the task candidate before the publication rebase. The recorded warm core SHA256 was `4893c4b57cce80ff4fe24aa4eca08a36f90f55661a4f0e4c66e4a99d193ae9a8`.

- Job 158986, RTX 4090, COMPLETED 0:0. `compat/tests/torch/test_torch_amp_boundaries.py::TestAmpBoundariesCUDA::test_fp32_rmsnorm_statistics_stay_finite_under_autocast` reported 1 passed and 0 skipped. Stdout SHA256 `6bd0ee16b3582763d862f0468d276c096d3a92ab906fd98cadf03d930a2325a3`.
- Job 158990, RTX 4090, COMPLETED 0:0. Exact captured rows 9384 and 9397 produced finite RMSNorm intermediates and a finite 4096-element input gradient (maximum absolute value 19.03125). Stdout SHA256 `dd5ce94097529f3f724d12e42c7d253ffb930e6bdea18844f079ae9679ae58ed`.

The regression scope is RMSNorm AMP. Four-GPU DP2×Ulysses2 training acceptance remains pending under job 159268. Six-GPU DP3×Ulysses2 job 159026 failed before its first training step with a FlashAttention backward OOM and is tracked separately.
