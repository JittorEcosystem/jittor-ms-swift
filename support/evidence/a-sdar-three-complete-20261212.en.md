# Group A: three SDAR originals complete applicable stages

Only these exact official nodes are accepted:

- `tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`
- `tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`
- `tests/train/test_sdar_loss.py::test_metrics_keys_present`

Swiftff512877,advantage.py2661cc49and candidateCore20a684b2are pinned. OriginalL1/L2are reused from253671.0:each backend passes3cases,3losses/12metrics match exactly,and actual inputs/losses require no gradients. Original assertions and existingatol=rtol=1e-5remain. Original functions have no optimizer,trajectory,checkpoint or backward;L3is source-inapplicable.

All calls use beta5,float32,token-mean. The historicalL4contract targets another node and is not extrapolated. A new contract lists exactly these three before execution,retaining the64×2048companion,1536active tokens,20warmups/20synchronized forward/backward iterations,comparator and thresholds. This is one shared companion measurement,not three independent experiments.

**256682.0**uses one qh04RTX4090,independent Native/Jittor processes sequentially. RootJob/numericStep complete0:0,fallback0.

| L4measurement | Native | Jittor | Ratio/limit |
|---|---:|---:|---:|
| Synchronized median | 0.517994ms | 1.235571ms | 2.385298 ≤3 |
| Peak allocated memory | 7342592B | 4725248B | 0.643540 ≤2 |
| Original numerical checks | Loss,four metrics,gradient samples/sum/norm | All pass | atol1e-4,rtol1e-5 |

Job8m10sincludes preparation/compilation and is for scheduling only. The inheritedjittor_token_mean_branch_selectedfield is an environment marker,not proof of a historical optimized branch; actual source is original2661.

All applicable stages are complete:A completeCUDA **38→41**,remaining **70→67**. ExistingL1–L4level counts are not duplicated;A141collected/five collection-pending stay unchanged. CPU-only supplements stay paused. Old beta3seq-sum norm failure and other scopes remain. Subsequent SiLU source repair is separately validated; no default-installation/full-library certification. [Stages,contract,reports and hashes](a-sdar-three-complete-20261212.json). Raw tensors,logs and caches remain outside the repository.
