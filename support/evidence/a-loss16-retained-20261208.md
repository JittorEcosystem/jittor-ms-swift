# A 组 RLSD／SDAR 既有阶段 / Retained A-group RLSD/SDAR stages

固定上游 / Fixed upstream: [MS-Swift ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。

## 中文

本记录复用7个RLSD和9个SDAR原例的既有CUDA证据，不重新运行GPU或原例，不增加通过计数。使用已核SHA256的原比较器，按原冻结float32值/梯度容差重新读取独立原生与Jittor逐节点张量：RLSD42个、SDAR46个，全部通过。RLSD最大值差0、最大梯度差2.384185791015625e-7；SDAR最大值差和梯度差均0。形状、dtype、实际cuda:0驻留以及None、零值和非有限值掩码按原契约核对，候选fallback均为0。原例setup/call/teardown通过，Swift源码前后清单一致。

RLSD复用独立原生Step`190689.16`和Jittor`190689.23`；SDAR复用原生`190689.26`和Jittor`190689.27`。原始测试文件SHA256分别为`033de466582ef1148b95554586955a6ed28bf60a7579e7f3d666a854bac592ed`和`d09fcb1911b31a17385ab42cfb64a3e91fe7993a8755d494a3edfea0bf96f0c4`。各节点的历史候选源码提交列在机器可读记录中；这些是私有冻结输入/CUDA观察器配置的限定证据，不证明当前默认安装已重新验收。

原例只覆盖loss/reweight函数前后向，没有优化器更新、checkpoint或恢复，L3不适用。L4与原例数值验收分开：RLSD仅复用四个forward分支、一个梯度路由和两个clip/sign边界的既有真实规模配套测量；SDAR仅复用逐节点已经记录的beta/mode/指标路径，不能将某个beta或形状的测量外推到其他配置。两条无性能要求的微小不变量原例保持L4不适用。完整逐节点L4原文保存在JSON记录中。

历史失败继续保留：RLSD较早五次预热的延迟超限；SDAR旧观察器导致的梯度失败；SDAR跨卡性能超限；SDAR beta3大输入seq-sum的CPU约简梯度范数比较失败。后者的同步延迟/显存是独立维度通过，但大输入完整梯度数组未保存，数值仍为部分，不能将其改记为完整数值通过或据此改生产loss。小输入9个原例的已过L2不重跑。普通耗时不算性能通过，未推广完整训练、默认runtime或整组支持；A150仍未完成。

## English

This record reuses retained CUDA evidence for seven RLSD and nine SDAR originals, with no GPU or original replay and no pass-count increase. The SHA-verified original comparator rereads independent native and Jittor per-node traces under the original float32 value/gradient tolerances. All42 RLSD and46 SDAR tensors pass. RLSD maximum value error is0 and maximum gradient error is2.384185791015625e-7; both SDAR maxima are0. Shapes, dtypes, actual cuda:0 residency and None/zero/nonfinite masks follow the original contract; candidate fallback is zero. Original setup/call/teardown passed and Swift source inventories remained unchanged.

RLSD uses native Step`190689.16` and Jittor Step`190689.23`; SDAR uses native`190689.26` and Jittor`190689.27`. Test-file SHA256 values are `033de466582ef1148b95554586955a6ed28bf60a7579e7f3d666a854bac592ed` and `d09fcb1911b31a17385ab42cfb64a3e91fe7993a8755d494a3edfea0bf96f0c4`. Historical candidate source commits appear per node in the machine-readable record. Coverage is limited to the private frozen-input/CUDA-observer configuration, without a fresh validation of the current default installation.

The originals test loss/reweight forward and backward, with no optimizer update, checkpoint or resume; L3 is inapplicable. L4 remains separate from original-node numerical acceptance. RLSD retains only its four forward branches, one gradient-routing path and two clip/sign edge companions. SDAR retains only the beta/mode/metric companion paths already recorded per node, without transferring results across beta values or shapes. The two tiny invariant originals without a performance requirement remain L4-inapplicable. The JSON record retains each node's exact L4 scope.

Historical failures remain: RLSD's earlier five-warmup latency breach, SDAR's old observer gradient failure, the cross-card SDAR latency failure, and the beta3 large-input seq-sum CPU-reduced gradient-norm failure. For the last case, synchronized latency/memory pass as a separate dimension, but the complete large-input gradient array was not retained; numerical status remains partial. This is not a full numerical pass or grounds to patch production loss. The nine accepted small-input original L2 cases are not replayed. Ordinary runtime is not performance acceptance. No full-training, default-runtime or whole-group support is granted; A150 remains incomplete.

## 逐节点原例 / Exact original nodes

| Official node ID | Native Step | Jittor Step | CUDA tensors |
|---|---|---|---:|
| `tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd` | `190689.16` | `190689.23` | 6 |
| `tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda` | `190689.16` | `190689.23` | 6 |
| `tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast` | `190689.16` | `190689.23` | 6 |
| `tests/train/test_rlsd_reweight.py::test_clip_bounds_respected` | `190689.16` | `190689.23` | 6 |
| `tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage` | `190689.16` | `190689.23` | 6 |
| `tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched` | `190689.16` | `190689.23` | 7 |
| `tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight` | `190689.16` | `190689.23` | 5 |
| `tests/train/test_sdar_loss.py::test_matches_reference_default_beta` | `190689.26` | `190689.27` | 5 |
| `tests/train/test_sdar_loss.py::test_matches_reference_other_beta` | `190689.26` | `190689.27` | 5 |
| `tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference` | `190689.26` | `190689.27` | 5 |
| `tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula` | `190689.26` | `190689.27` | 7 |
| `tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta` | `190689.26` | `190689.27` | 6 |
| `tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss` | `190689.26` | `190689.27` | 4 |
| `tests/train/test_sdar_loss.py::test_grad_only_through_student` | `190689.26` | `190689.27` | 6 |
| `tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate` | `190689.26` | `190689.27` | 4 |
| `tests/train/test_sdar_loss.py::test_metrics_keys_present` | `190689.26` | `190689.27` | 4 |

## 原件索引 / Raw evidence index

The [machine-readable record](a-loss16-retained-20261208.json) lists raw SHA256 values, historical source commits and per-node L4 boundaries. The private audit `evidence/desktop-loss16-retained-stage-audit-20261208.json` has SHA256`adee963ee5c29a62bd0e7fc43ca1984bdb5aa06de85af5f00e62e772817911ac` and preserves the earlier ledger rows. New offline comparison SHA256: RLSD`fa4bdfec6de59f210c94cf08393735707d95892d8d3695a4d454c51c8d8069e7`; SDAR`20421892deea2b44b0b569c08dcef99606f80cb23b33df729d0a1929d6b9068d`. Raw logs and arrays remain outside the repository.
