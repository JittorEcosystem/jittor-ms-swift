# B 组 Mini-InternVL-4B（Phi3）原例 L1 验证

[证据与完整适用范围](../support/evidence/b-mini4b-phi3-original-l1-20261210.md) · [公开字段](../support/evidence/b-mini4b-phi3-original-l1-20261210.json) · [去重验收统计](validation.md#fully-accepted-unit-tests)

固定 ff512877 的 `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` 在 Native `253541.0` 与 Jittor `254019.4` 各用一张 RTX 4090 完成原四次生成，分别 1 passed、0 skipped，候选回退计数 0。模型为 Mini-InternVL-Chat-4B-V1-5、BF16，两端 Transformers 4.46.3，原函数和 helper 字节不变；**该函数没有响应相等或固定文本断言**。

此次候选使用含产品源码修复的未发布 core/compat 快照；Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa` 不是可安装 commit，不表示默认安装通过。没有运行时数学替换。四次输入 ID 一致；图像生成在第 12/45 个 token 分叉，L2 待验收，不以措辞差异单独判定数值失败。原源码的 L3/L4 不适用，计时和显存只用于排程。

本记录仅增加该节点 CUDA L1；完整节点验收及 `aggregate_full` 数量保持不变。原始日志、JUnit、模型／媒体和旧失败仓外留存。[English](validation-b-mini4b-phi3-l1-20261210.en.md)。


修复后复测：`254377.1` 在单4090上完成原四次调用，原pytest1 passed、fallback0。真实Embedding BF16门控与12项CUDA回归通过；新未发布tree为8e831399。L2未验收，已有L1/完整节点计数不重复增加。详见上方证据页的修复源码复测节。
