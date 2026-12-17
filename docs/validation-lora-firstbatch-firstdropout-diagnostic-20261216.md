# LoRA 训练入口与首个 dropout 诊断（2026-12-16）

原节点 `tests/export/test_quant.py::test_lora_merge_export_minimal` 的既有 L1 保留。本记录没有新增完整官方 node、L1、L2/L3/L4 或默认安装信用。

`268833.0`（单张 RTX 4090）只验到原 training-step 入口前缀：五个输入张量实际值逐位一致，CPU seed42/n19 sampler 顺序一致。未执行 forward、dropout 或 optimizer update，不能称训练通过。

`268875.0`（单张 RTX 4090）的首个 dropout 数值失败。实际 FP32 CUDA 输入 `[1,140,896]` 与 Native 逐位相同；输出 43,467 位型差异，分解为 11,929 个 keep/drop 差异和 31,538 个双侧保留值的缩放差异。Native counter 为 0→4，候选为 0→125440；没有比较不同编码 RNG state 的原始字节。CPU 重建 Native Philox recipe 的 mask/output 差异均为零，只解释 Native recipe，不证明候选修复或通过。实际 grad/no_grad Python 分支未直接捕获。

这是明确失败阶段，后续通用修复及复测待另行验收；不得用输入一致替代 dropout/训练/合并导出验收。见[结构化证据](../support/evidence/b-lora-firstbatch-firstdropout-diagnostic-20261216.json)与[既有 L1](../support/evidence/b-lora-merge-unobserved-state-20261211.md)。
