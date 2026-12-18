# Qwen3Guard 首次前向数值验收

[English](a-qwen3guard-splitkv-20261219.en.md) · [校验数据](a-qwen3guard-splitkv-20261219.json)

[官方 test_qwen3_guard](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py) 的修复配置通过原提示末位 L2。复用原生 241899.0，候选 278107.0 在 cscg-qh04 单张 RTX 4090 上运行 98 秒。输入的 303 个 token 和掩码一致，310 个实际加载的 BF16 参数均与检查点匹配。151,936 个输出逐位一致，原绝对和相对容差均为 0.01，历史超差数为 103,516。FlashAttention 命中 28 次，回退为零。

277963.0 的原生 CUDA 记录显示预填充使用分段计算和合并内核。Jittor [873ab3b92](https://github.com/King-Wood-Shen/jittor/commit/873ab3b9233c7f7f5d8477455c156e916116dd43) 将官方 FlashAttention 的分段选择逻辑用于方阵因果预填充。278084.0 在首层原生输入上逐位复现原生输出，历史候选输入仍有 85 处差异。整模结果来自独立采集。原比较器的源码字段取自历史合同，实际版本以本次核对的两份源码哈希为准。

[历史 L1 和限定 L4](a-guard-reviewed-20261217.md) 沿用原记录。此次未重跑两项，也未对新配置做性能推断。固定版完整验收数不变。
