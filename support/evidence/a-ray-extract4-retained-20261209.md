# A 组 Ray extract_active 留存证据 / Retained A-group Ray extract_active evidence

固定上游 / Fixed upstream: [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)。元数据及原件 SHA256 / Metadata and raw evidence hashes: [JSON](a-ray-extract4-retained-20261209.json)。

## 中文

复用既有 GPU 阶段，没有新运行，不改变聚合计数。独立原生 PyTorch `190689.42` 与 Jittor `190689.46` 各在一张 RTX 4090 上通过四个未改动原例的 setup/call/teardown；匹配输入的独立数值阶段为 `190689.47` / `190689.48`，每个 Step 使用一张 GPU。原始测试与相关生产文件的 SHA256 均与固定源码一致；候选回退为 0→0。适用范围限于历史固定 runtime 和私有 CUDA 默认设备/驻留观察器，不证明当前默认安装、Megatron 分布式训练或整个单测行通过。

四个节点均属于 `tests/megatron/test_ray_gkd.py`：

| Node suffix | Retained tensors | Scalar elements | Scope |
|---|---:|---:|---|
| `test_extract_active_opsd_aligns_by_mask_across_lengths` | 9 | 125 | Inputs and actual outputs / 输入及实际输出 |
| `test_extract_active_non_opsd_uses_student_labels` | 9 | 118 | Inputs and actual outputs / 输入及实际输出 |
| `test_extract_active_non_opsd_full_logits` | 6 | 117 | Inputs and actual outputs / 输入及实际输出 |
| `test_extract_active_opsd_count_mismatch_raises` | 5 | 87 | Inputs only / 仅输入 |

两侧数值追踪逐字节相同，29 个张量、447 个标量的值、形状、dtype 和 `cuda:0` 设备记录一致。原合同为 float32 `atol=rtol=1e-5`，整数精确相等。异常节点的原例 try/except 也会接受自身抛出的 sentinel AssertionError；保留原例通过和 5 个输入张量一致的事实，但现有观察器没有记录被测函数的异常事件，不能据此独立证明它确实抛错。前三项有实际输出证据；异常行为的额外证明仍缺失。

原例没有优化器、checkpoint 或恢复，L3 不适用。下列既有 L4 仅为事前声明形状的伴随路径，均 5 次预热、20 次同步测量，延迟门槛 3 倍、峰值 allocated 显存门槛 2 倍；不外推训练、加载时间或整个文件。原始 count-mismatch 节点没有性能路径，不由这些伴随测试获得性能通过。

| Companion | Native / Jittor Step | Shape | Latency ratio | Peak allocated ratio |
|---|---|---|---:|---:|
| Non-OPSD top-k | `190689.61` / `190689.62` | B4 S1024 V4096 K32 | 2.034083 | 0.835240 |
| Full logits | `190689.63` / `190689.64` | B4 S1024 V4096 | 1.899345 | 0.833952 |
| OPSD equal count | `190689.65` / `190689.66` | B4 student S1024 teacher S1280 V4096 K32 | 1.916146 | 0.836992 |

旧无效性能记录 `190689.60` 保留，不改记为通过。A150 整体仍未完成。

## English

This record reuses retained GPU stages without a new run or aggregate count change. Independent native PyTorch `190689.42` and Jittor `190689.46` each passed setup/call/teardown for four unchanged originals on one RTX 4090. Matched-input numerical steps were `190689.47` / `190689.48`, each using one GPU. Test and relevant production source hashes match the fixed upstream; candidate fallback remained 0→0. Coverage is limited to the historical pinned runtime and private default-CUDA placement observer. It does not certify the current default installation, distributed Megatron training or the whole unit-test row.

The table above identifies all four exact nodes and their retained tensors. Both numerical traces are byte-identical: 29 tensors and 447 scalars match in value, shape, dtype and recorded `cuda:0` placement. The frozen contract used float32 `atol=rtol=1e-5` and exact integer equality. The count-mismatch original's try/except can also accept its own sentinel AssertionError. Its original pass and five equal input tensors remain facts, but the observer did not record a callee exception event. They therefore do not independently prove that the callee raised. The other three nodes retain actual outputs; additional exception-behavior evidence remains missing.

The originals have no optimizer, checkpoint or resume, so L3 is inapplicable. The three retained L4 companions cover only their predeclared shapes and paths shown above: five warmups, 20 synchronized measurements, maximum latency ratio 3 and peak allocated-memory ratio 2. They do not extend to training, load time or the full file. The count-mismatch original has no performance path and receives no performance credit from these companions. Invalid historical performance Step `190689.60` remains retained, without relabeling it as a pass. The full A150 inventory remains incomplete.

## 原件位置 / Private raw archive

Raw arrays, logs, placement traces and scheduler receipts remain outside the repository under `support-unit-sol/evidence/ray-gkd` and `messages/outbox`. The private re-audit SHA256 is `4df611d35a3b7e1c78200b51113a1376177cbff76fbb232555e2ee9e9e496b8b`. The linked metadata lists individual SHA256 values. No raw model or cache is published here.
