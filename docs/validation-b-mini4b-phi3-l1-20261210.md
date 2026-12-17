# B 组 Mini-InternVL-4B（Phi3）原例 L1 验证

[证据与完整适用范围](../support/evidence/b-mini4b-phi3-original-l1-20261210.md) · [公开字段](../support/evidence/b-mini4b-phi3-original-l1-20261210.json) · [去重验收统计](validation.md#fully-accepted-unit-tests)

固定 ff512877 的 `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` 在 Native `253541.0` 与 Jittor `254019.4` 各用一张 RTX 4090 完成原四次生成，分别 1 passed、0 skipped，候选回退计数 0。模型为 Mini-InternVL-Chat-4B-V1-5、BF16，两端 Transformers 4.46.3，原函数和 helper 字节不变；**该函数没有响应相等或固定文本断言**。

此次候选使用含产品源码修复的未发布 core/compat 快照；Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa` 不是可安装 commit，不表示默认安装通过。没有运行时数学替换。四次输入 ID 一致；图像生成在第 12/45 个 token 分叉，L2 待验收，不以措辞差异单独判定数值失败。原源码的 L3/L4 不适用，计时和显存只用于排程。

本记录仅增加该节点 CUDA L1；完整节点验收及 `aggregate_full` 数量保持不变。原始日志、JUnit、模型／媒体和旧失败仓外留存。[English](validation-b-mini4b-phi3-l1-20261210.en.md)。


修复后复测：`254377.1` 在单4090上完成原四次调用，原pytest1 passed、fallback0。真实Embedding BF16门控与12项CUDA回归通过；新未发布tree为8e831399。L2未验收，已有L1/完整节点计数不重复增加。详见上方证据页的修复源码复测节。

## 当前源码的默认配置原例复测（2026-12-16）

候选 `268644.0` 在 qh07 使用 1 张 RTX 4090，原 pytest **1 passed、0 failed/error/skip**；作业和数字 Step 均 COMPLETED 0:0。默认构造器没有新增参数，默认模板与 jinja 共四次生成完整执行，原 max_tokens=128、输入、BF16、随机种子和官方函数保持不变。四次生成长度为 21/128/21/54，结束后 541 个参数均有实际 CUDA 设备存储，fallback=0；本轮未重读全部参数值。

源码为未发布 Git tree `56ccac15cb9a32099e079fa5abe927c60a7d8982`（基线 commit `e4217614af297cb75700ba333d64e9bed0d8eaad`），实际 core SHA256 `79fed6fe4f97edb47a7a19803abaddfe1270329b887d03d51f637e17eb935cda`。该快照包含 CUDA Python 标量除法、公共 FlashAttention 窗口/因果边界及 NVRTC 加载修复；它不是当前可安装 commit。本证据不发布这些公共源码，也不认证默认安装。

此前 `268437.0` 的 76 个 CUDA 组件通过直接复用。剩余四个 BF16 模型头形状节点在本 Step 全部通过、零跳过；这些节点显式关闭外部 native FlashAttention 入口，验证公共 facade 的 CUDA SDPA 回退边界，不等于 fused FA2 内核验收。旧失败与加载错误保留。

本次只补充既有 L1 的当前源码复测，不新增 L1 unique 或完整节点计数。完整数值 L2 仍待验收；L3/L4 对此原函数不适用。整卡采样峰值 10,322 MiB，仅用于排程，不是分配器峰值或性能通过。JUnit、四次生成 ID 摘要和回执哈希见[公开字段](../support/evidence/b-mini4b-default-revalidation-20261216.json)；原始日志、资产与缓存仓外保留。
