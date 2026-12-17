# Embedding 原例 Native L1/L3 验收

`tests/train/test_embedding.py::test_embedding` 的独立 Native 原例已完成：**267216.0，qh04，1张RTX4090，COMPLETED0:0**；真实设备UUID为`GPU-f54b1242-12ae-0c83-66b0-1c08461046ec`。原pytest setup/call/teardown全部通过，零跳过；固定Swift ff512877、Torch2.11.0+cu130、Transformers4.56.2、私有匹配FlashAttention2.8.3运行时，原模型/数据/训练参数未改。

保留1745训练/17验证行、batch4、累积4、完整epoch、437微步和110次更新。22份checkpoint5、10、…、110全部逐文件SHA并完整读回adapter、optimizer、scheduler、RNG；392份适配器状态与保存时模型相等，392个优化器计数在每份checkpoint均达到相应global_step，checkpoint之间有参数变化。BF16、FlashAttention2实际前后向已执行；varlen_fwd34328次、varlen_bwd12236次、dense_fwd616次。训练loss和grad_norm记录均有限，保留原最后1样本微批及最终grad_norm0的日志。

必要证据35文件另加manifest，共19,751,173字节；归档2,404,019字节，SHA256 `5c479a51a775d7294f3860c6d68a34e9f97af856b0f7ff3184182081b08c5552`。独立终态审计核对Slurm、设备、JUnit、全部回执SHA、优化器计数原始标量SHA及训练日志。原checkpoint合计1,341,900,181字节，在独占节点scratch内完整保存和读回，成功后清理；不声明永久保留原文件。

Step总耗时326秒，Torch记录峰值allocated1,387,915,264字节（约1.293GiB）、reserved1,455,423,488字节（约1.355GiB）。这些数据只供排程，包含观察与读回开销，不是L4基线。

**仅Native侧原例L1/L3通过。Jittor完整原例、L2和L4仍待验收，A组完整43/剩余65不变。** 旧Candidate251082.0仅单步诊断，继续保留原失败。运行时为记录的私有隔离覆盖，不证明默认安装或整库支持。

[机器可读证据与逐文件清单](a-embedding-native-original-267216-20261216.json)。
