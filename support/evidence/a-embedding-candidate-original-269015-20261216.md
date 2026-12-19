# Embedding 原例 Jittor L1/L3 验收

`tests/train/test_embedding.py::test_embedding` 已在 **269015.0、qh17、1张RTX4090、COMPLETED0:0** 完成原pytest：1passed、0skip，设备UUID为`GPU-03f24f7f-9514-c906-f455-97cd5021f68e`。使用固定Swift ff512877、Transformers4.56.2及干净公开cuda提交[9896a644](https://github.com/King-Wood-Shen/jittor/commit/9896a64404ed52118a3f80b21935e9341c525e11)。旧私有运行时的sum_out占位已通过复用公开实现恢复，未新增生产补丁；此前268858.0/268911.0失败继续保留，不计通过。

保留原1745训练/17验证行、batch4、累积4、BF16、FlashAttention2、完整epoch：437微步、110更新、22次验证和22份checkpoint5至110。702份模型参数核实实际CUDA驻留；392份FP32 adapter在每份checkpoint均相对初始及前一份发生变化。adapter保存值与现场模型相等；optimizer完整加载后与现场状态逐值SHA相等，392个优化器计数在每份保存均达到对应global_step，最后为110；scheduler和RNG完整读回。记录中的loss与grad_norm均有限，保留最后单样本微批及grad_norm0，不把零梯度范数隐藏。

Dense和packed真实BF16 Flash前后向预检均通过，Q/K/V梯度有限且非零。原训练观察到12236次varlen前向和12236次反向Python分派；这是观察边界计数，不宣称覆盖全部内部CUDA重放或用其比较性能。实际加载Jittor core、jit utils和Flash扩展的ELF SHA均保存，框架fallback0。

独立审计核对Slurm终态、真实设备、JUnit、全部manifest SHA、22份checkpoint的完整读回记录、392个优化器计数以及22次有限验证日志。归档37文件共22,035,866字节（其中manifest列出36文件），压缩后2,525,199字节，SHA256 `63caf1a1db13003ae77f09d25409e66b5276de64418caa5bb209fa2edfcc1802`。原checkpoint合计1,336,125,832字节，在独占节点scratch完成保存及读回后按协议清理，不声明永久保留原文件。

Step总耗时2169秒、pytest1092.95秒、训练记录1059.3557秒；包含冷启动、算子初始化、观察与保存读回。实测allocator峰值allocated1,513,934,336字节（1.410GiB）、reserved1,670,381,568字节（1.556GiB）仅供排程，不授L4。保留DataLoader现有单线程预取兼容警告，不授工作进程语义完全等价。

**Jittor原例L1/L3通过；Native267216.0直接复用。** 本项不授L2/L4、resume/推理或整库默认安装支持。两端训练轨迹未受控冻结，不将各自loss或初始微批不同的结果当作数值对齐。A组完整43/剩余65保持不变，原目标未结项。

[机器可读证据和逐文件SHA](a-embedding-candidate-original-269015-20261216.json) · [前置首错及恢复](a-embedding-candidate-original-recovery-20261216.md)。

## 初始参数和数据顺序

279388.0 在 cscg-qh04 单张 RTX 4090 上依次检查两端数据加载，用时 491 秒。官方用例版本 ff512877，Transformers 4.56.2，候选核心 168bd96c0。两端均在首次前向前停止。196 个 LoRA A 和 196 个 LoRA B 初值，以及依次取出的 437 个微批各自的输入 ID、注意力掩码和标签，形状、数据类型与 SHA-256 全部一致。候选后端回退为零。

两份 JSON 记录的 SHA-256 均为 `0403e988e2d674a6d70dcaafc064c7b5826493a2c1061d8257369b1d9fb89949`。本次未验证梯度与更新，保留 267216.0 和 269015.0 原有结论。
