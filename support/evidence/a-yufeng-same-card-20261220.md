# YuFeng-XGuard · 同卡 CUDA L2

`tests/test_align/test_template/test_llm.py::test_yufeng_xguard` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

PyTorch `241928.0` · [Jittor 873ab3b92](https://github.com/King-Wood-Shen/jittor/commit/873ab3b9233c7f7f5d8477455c156e916116dd43) `280946.0` · Transformers 4.56.2

Slurm 在 cscg-qh04 分配 1 张 RTX 4090，物理卡号 0，与原生记录相同。候选 Step 与父作业均正常退出。双端模型修订和权重哈希一致，310 个 BF16 参数张量均位于 cuda:0。315 个输入 ID、掩码和 151,936 个末位 FP32 有限值逐字节一致。原比较器按绝对和相对容差各 0.01 核验，最大绝对误差和超差数均为零。

修复配置命中 FlashAttention 28 次，后端零回退。保留早期跨卡作业 278131 的失败状态。原生 Step、L1 与限定 L4 均复用既有记录，整项与固定版通过数不变。

[JSON](a-yufeng-same-card-20261220.json) · [L1](a-guard-reviewed-20261217.md) · [278131.0](a-yufeng-splitkv-20261219.md) · [L4](a-yufeng-paired-l4-20261211.md)
