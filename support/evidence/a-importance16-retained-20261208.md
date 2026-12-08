# A 组 importance sampling 原例 / A-group importance sampling originals

固定上游 / Fixed upstream: [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)。测试源码 SHA256: `49ea04cc07c75d97a51982c9671adc954a6b6cadfc7b42a614bd9806660aba91`。

## 中文

本次只复核既有原件，没有新 GPU 运行或新增通过计数。独立原生 PyTorch Step `190689.35` 和 Jittor Step `190689.36` 的16个原例 setup/call/teardown 均通过，各分配一张 RTX 4090（qh08）。两侧逐节点 trace 记录60个实际 `cuda:0` 张量及5个指标字典。原始候选的阈值节点有两个 bool.sum 输出 dtype 为int32而原生为int64，旧 L2 比较仍为失败。

阈值节点另用 Jittor Step `232128.0` 的修复后原例（qh09，1张RTX4090，`COMPLETED 0:0`，1/1，fallback0）与原生固定输入比较，6个CUDA张量的形状、dtype和值完全一致，两个计数dtype为int64。其他15节点复用原先的逐节点数值通过。将阈值节点替换为其修复后证据后，合计60个张量、265个张量标量与15个指标标量完全一致，None/零/非有限值掩码未新增差异。两套候选的fallback均为0，Swift源码前后清单一致。不是把旧dtype失败改记通过。

范围：15个节点的候选framework/compat固定为`507742d6c03fcad9a8609d078811dc5c4f7eea00`；阈值修复固定为`2656f4954c50a72e751c86ab014083036d97bcd0`。既有私有默认CUDA设备/驻留观察器只在原例返回后将数值复制到主机作记录。历史CUDA证据保留，不能仅因源文件默认创建CPU张量而排除GPU适用性，也不代表当前默认安装已复验。

适用性：源文件只导入torch，定义本地MockGRPOTrainer、MockAccelerator和指标计算；未调用Swift生产训练器或vLLM引擎，没有优化器更新、checkpoint、恢复或性能断言。L3/L4不适用，不授予性能通过或生产vLLM支持。旧台账中与既有L4不适用结论矛盾的通用“待测速”文字已备份后更正。聚合计数保持不变，A150整体尚未完成。

## English

This review reads retained evidence only, with no new GPU run or pass count. Independent native PyTorch Step `190689.35` and Jittor Step `190689.36` each passed setup, call and teardown for all16 originals, using one RTX4090 on qh08 per step. Per-node traces record60 tensors actually on `cuda:0` and five metric dictionaries. In the original candidate, two bool.sum outputs in the threshold node had int32 dtype instead of native int64. That earlier L2 comparison remains failed.

The threshold node instead uses the separately repaired Jittor original at Step `232128.0` on qh09, allocated one RTX4090 and completed with exit0:0, one pass and zero fallback. Against the frozen native inputs, its six CUDA tensors match exactly in shape, dtype and value; both count outputs are int64. The other15 nodes retain their earlier per-node numerical acceptance. Combining those records yields60 matching tensors,265 tensor scalars and15 metric scalars, with matching None/zero/nonfinite masks. Both candidate records report zero fallback and unchanged Swift source inventories. The old dtype failure is not relabelled as a pass.

The15 original candidate nodes use framework/compat commit `507742d6c03fcad9a8609d078811dc5c4f7eea00`; the repaired threshold uses `2656f4954c50a72e751c86ab014083036d97bcd0`. The private default-CUDA placement observer copies values to the host only after test return. Existing CUDA evidence is preserved rather than excluded because default source factories would otherwise use CPU. This is not a fresh validation of the current default installation.

The file imports only torch and implements local MockGRPOTrainer, MockAccelerator and metrics. It invokes no Swift production trainer or vLLM engine and contains no optimizer update, checkpoint, resume or performance assertion. L3/L4 are inapplicable; no performance or production-vLLM support is granted. Generic pending-performance blocker text, which contradicted the existing L4 inapplicability record, was backed up before correction. Aggregate counts are unchanged; full A150 completion remains open.

## 逐节点索引 / Per-node index

All nodes are in `tests/train/test_vllm_importance_sampling_basic.py`.

| Class::node | Candidate Step | CUDA tensors |
|---|---|---:|
| `TestVLLMImportanceSampling::test_token_truncate_basic` | `190689.36` | 3 |
| `TestVLLMImportanceSampling::test_token_mask_basic` | `190689.36` | 3 |
| `TestVLLMImportanceSampling::test_sequence_truncate_basic` | `190689.36` | 3 |
| `TestVLLMImportanceSampling::test_sequence_mask_basic` | `190689.36` | 3 |
| `TestVLLMImportanceSampling::test_threshold_sensitivity` | `232128.0` | 6 |
| `TestVLLMImportanceSampling::test_completion_mask` | `190689.36` | 3 |
| `TestVLLMImportanceSampling::test_edge_cases` | `190689.36` | 3 |
| `TestVLLMImportanceSampling::test_safety_bound` | `190689.36` | 3 |
| `TestISCorrectionMetrics::test_ess_uniform_weights` | `190689.36` | 3 |
| `TestISCorrectionMetrics::test_ess_varied_weights` | `190689.36` | 3 |
| `TestISCorrectionMetrics::test_clipped_frac_token_truncate` | `190689.36` | 3 |
| `TestISCorrectionMetrics::test_clipped_frac_token_mask` | `190689.36` | 3 |
| `TestISCorrectionMetrics::test_clipped_frac_sequence_level` | `190689.36` | 3 |
| `TestOffpolicyMetrics::test_kl_divergence_same_policy` | `190689.36` | 4 |
| `TestOffpolicyMetrics::test_k3_kl_estimator` | `190689.36` | 6 |
| `TestOffpolicyMetrics::test_chi2_divergence` | `190689.36` | 8 |

## 原件 / Evidence

The [machine-readable summary](a-importance16-retained-20261208.json) lists every raw SHA256 and exact node. The complete private audit is `evidence/desktop-importance16-retained-audit-20261208.json`, SHA256 `35a73d9e0b5445f8e9554875fe73d663d80931cf3db700310f003ef13d68ee16`; it retains the prior ledger rows. Raw logs and arrays remain outside the repository.
