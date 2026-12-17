# A 组分类训练更新停滞 / A-group classification update stalls

固定上游 / Fixed upstream: [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py)。

## 中文

本记录更正完整训练的验收边界。两条分类原例的未修改 pytest、checkpoint 保存和推理调用均完成，原始 JUnit 通过与零回退记录保留。新审计证明 Trainer 全局步数不能代表实际参数更新数；不授予两条候选配置的完整训练 L3，也不把后段停滞当作成功收敛。

| 官方 node | 原生 / 候选 Step | Trainer 最终步数 | 证实的优化器状态 |
|---|---|---:|---|
| `tests/train/test_cls.py::test_llm` | `239252.0` / `246783.0` | 248 | 393 个参数状态在 global 50 与 248 均为 step 50；5 份 adapter 完全一致 |
| `tests/train/test_cls.py::test_mllm` | `247237.0` / `248883.0` | 62 | 337 个参数状态在 global 50 与 62 均为 step 25；1,011 个优化器数组与两份 adapter 完全一致 |

原生同配置 checkpoint-50 与最终 checkpoint 的 adapter 有变化。候选后段日志连续显示零梯度，与实际状态停滞一致。参数状态通过仅允许 NumPy 数据类型的读取器离线检查，没有导入 Torch/Jittor 或执行模型。原例保存的推理输入逐条一致：文本分类原生正确18/20、候选19/20；多模态分类原生5/5、候选4/5。这些样本事实不构成严格匹配初始状态/版本/轨迹的 L2，也不设置新的质量阈值或统计主张。

根因尚未在这两条作业中因果验证。已存在的 `e3304d0b9e4c139c2cfb8af5b168307305d04757` 只调整单 worker 预取时机；它针对后台模板 `inference_mode` 与主线程共享原生梯度标志的风险。当前旧候选没有该修复。此记录不宣称该补丁已经应用、修复本问题或通过 GPU 验收。其他 SFT/DPO 用例未因本次发现自动撤销或重跑。

原始通过、旧验收描述及完整日志均保留；公开文本分类记录撤回此前完整训练 L3 的表述，保留原始调用/保存/推理事实。聚合原始执行计数不变；A150整体未完成。

## English

This record corrects the scope of training acceptance. Both unchanged classification pytest originals completed checkpoint saving and inference, and their raw JUnit passes and zero-fallback records remain retained. The audit proves that Trainer global steps are not actual parameter-update counts. Neither candidate configuration receives complete-training L3, and the stalled tail is not described as successful convergence.

For `test_llm`, candidate Step `246783.0` reaches global step248, but all393 optimizer parameter states remain at step50 in checkpoints50 and248, and all five saved adapters are byte-identical. For `test_mllm`, candidate Step `248883.0` reaches global step62, but all337 parameter states remain at step25 at global50 and62; all1,011 optimizer arrays and both adapters are identical. Native references are Steps `239252.0` and `247237.0`; their checkpoint50 and final adapters differ.

The candidate zero-gradient logs agree with the stalled states. A NumPy-data-only reader checks the serialized optimizer artifacts offline, without importing Torch/Jittor or running a model. Saved inference inputs match row by row: text classification has native18/20 versus candidate19/20 correct; multimodal classification has native5/5 versus candidate4/5. These samples do not establish matched-initial-state/version/trajectory L2, a new accuracy threshold or a statistical claim.

The causal source is not yet validated in these jobs. Existing commit `e3304d0b9e4c139c2cfb8af5b168307305d04757` adjusts single-worker prefetch timing to avoid a background template inference_mode scope overlapping main-thread training with shared native gradient flags. The old candidates lack it. This record does not claim it has been applied, fixes these cases or has passed GPU acceptance here. Other SFT/DPO cases are not automatically revoked or replayed.

Raw passes, prior acceptance wording and full logs remain retained. The public text-classification record withdraws its former complete-training L3 wording while keeping original call/save/inference facts. Aggregate original execution counts are unchanged; A150 remains incomplete.

## 原件索引 / Evidence

The [machine-readable audit](a-cls-training-update-stall-20261209.json) records exact checkpoints and hashes. Full private receipts are `evidence/cls-qwen15b-official/desktop-cls-retained-quality-and-update-audit-20261209.json` (SHA256 `023ed2f70bb3ace6b1474c86a05ad41f80a11965bba76c37af8a189385bb81ea`) and `evidence/cls-mllm-official/desktop-248883-terminal-training-update-audit-20261209.json` (SHA256 `89301b9ff4d08834ffac4fe85dcbd164010523c911b91315929fab16e8c877c4`). Raw models, logs and optimizer arrays remain outside the repository.
