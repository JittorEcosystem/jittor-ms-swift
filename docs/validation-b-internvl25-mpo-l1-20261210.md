# B 组 InternVL2.5-1B-MPO 原例 L1 验证

[证据与完整适用范围](../support/evidence/b-internvl25-mpo-original-l1-20261210.md) · [公开字段](../support/evidence/b-internvl25-mpo-original-l1-20261210.json) · [去重验收统计](validation.md#fully-accepted-unit-tests)

候选 `254192.2` 在一张 RTX 4090 完成未改动的 ff512877 官方节点 `tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo`：1 passed、0 skipped，英文与图片中文两条原固定 gold 均精确通过。637 个 BF16 参数张量逐项与原 checkpoint 相同，Transformers 4.46.3；pytest 后原源码、C617 core 前后一致和 fallback=0 校验已执行。

**Job 与 Step 仍为 FAILED**：pytest 后采集 UUID 回执时，缺失 `_DeviceProps.uuid` 导致 `AttributeError`。原 `runtime-end.json` 未写出且未补写。独立衍生核验检查32个原归档文件 SHA、JUnit 与 sacct Step，不把失败 Job 改称成功。Native `248957.0` 英文 gold 通过、图片中文 gold 失败，Native 原例未全过，不授予双端 L2。

候选为含产品源码修复的未发布 Git tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa`，不是可安装 commit；没有运行时数学替换，默认安装未认证。L2 未验收，原源码的 L3/L4 不适用。仅 CUDA L1 增加一条，完整节点验收与 `aggregate_full` 不变。原件均仓外保留。[English](validation-b-internvl25-mpo-l1-20261210.en.md)。

## 2026 年 12 月 17 日原生复测

PyTorch 2.13.0+cu130、Transformers 4.46.3 与 FlashAttention 2.8.3.post2 在 cscg-qh06 单张 RTX 4090 上通过 `274557.0`，耗时 44 秒。保留旧模型类型别名和入口导入，原函数与辅助函数 AST 一致。25 份输入校验通过，637 个 BF16 参数张量均在 cuda:0。英文问候和图片中文三句全文均与官方预期一致。旧原生 `248957.0` 缺少 FlashAttention 2，未生成第三句。

复用候选 `254192.2` 通过的文本断言。其 UUID 采集失败状态保留。两端尚缺完整逐步 logits 和缓冲区比对，L1 不重复计数，L2 和完整节点计数不变。 [设备与回执摘要](../support/evidence/b-internvl25-mpo-native-274557.json)

## 2026 年 12 月 18 日数值复核

原生 `274612.0` 与 Jittor `274618.0` 在 cscg-qh06 各使用一张 RTX 4090，原有两条文本断言均通过，两个 Step 均成功。候选回退为 0。首次采集 `274613.0` 因编译产物摘要不同在模型运行前结束。后续采集独立核验源码树 `3305bc2b`、补丁及重编译核心 `2535eca5`，保留原 L1 的设备采集失败记录。

**L2 未通过。** 两端 637 个参数均匹配 checkpoint，25 个缓冲区逐值一致。按预先设定的绝对和相对容差各 0.01 比对，每步 151674 维的 logits 在 67 步中均有超差，最大绝对差 1.296875。原生记录 362 个数组，候选记录 361 个，缺少视觉输入 pixel_values。无法据此确定视觉差异的首个来源。此次只补充证据，保留既有 L1，完整验收计数不变。 [逐步比对](../support/evidence/b-internvl25-mpo-comparison-274618.json)
