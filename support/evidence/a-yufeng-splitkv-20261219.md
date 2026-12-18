# YuFeng-XGuard 末位数值跨卡复核

[English](a-yufeng-splitkv-20261219.en.md) · [原始字段与哈希](a-yufeng-splitkv-20261219.json)

**同卡检查失败，父作业 278131 保留 FAILED 1:0。** [官方 test_yufeng_xguard](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py) 的候选数值采集 278131.0 在 cscg-qh04 使用一张 RTX 4090，32 秒完成，退出码为 0。旧比较器要求分配的物理卡号一致，原生 241928.0 记录为 0，候选为 2。原断言及设备记录均保留。

候选使用 Jittor [873ab3b92](https://github.com/King-Wood-Shen/jittor/commit/873ab3b9233c7f7f5d8477455c156e916116dd43) 和 FlashAttention 060c9188，28 次命中，零回退。两端的模型修订版、权重哈希、315 个输入 token 和掩码一致。独立读取两个原始数组，对 151,936 个有限值逐元素计算绝对误差，按原绝对和相对容差各 0.01 核验。最大绝对误差和超差数均为零，旧比较曾有 80,299 个超差值。

仅记录跨卡末位数值一致。[历史 L1](a-guard-reviewed-20261217.md) 和[限定 L4](a-yufeng-paired-l4-20261211.md) 独立保留。本次未重跑原生端，未增加整项通过数。
