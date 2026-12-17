# 切换数值对照与 BF16 CUDA 原例通过

[中文](c-switching-l2-bf16-cuda-20261208.md) · [English](c-switching-l2-bf16-cuda-20261208.en.md)

切换 L2 复用原生 247100.6 与候选 248811.3 的实际 CUDA logits。原例明确将 LoRA A/B 与 Adapter 权重及偏置初始化为全 1；双端使用同一 StructBERT revision 561c9b4cb4926a6f65d9d50c27ae4d8da7e31912。四组独立原操作数在 rtol=1e-5、atol=1e-8 下通过，最大绝对误差 1.043081283569336e-7。保留两次原比较、meta 卸载及切换，覆盖默认线程配置，不覆盖 USE_UNIQUE_THREAD=0 可选分支。候选实际源码为 0de4584ce2be7d824ab7494333fec8ecfdf5f335。

BF16 L1 复用原生 247100.1，候选 248766.4 的实际源码为 88d99e194fc560346efc2c095205f08b925a94df。官方各阶段通过；原第172行两侧 logits 均为 CUDA bfloat16，fallback0。共享 Embedding padding 掩码修复保留半精度及 padding 零梯度语义；248766.3 的16项CPU/CUDA定向回归通过。此前数值失败保留记录。双端随机适配器初始化未对齐，本项不记独立跨框架 BF16 L2 通过。

各 Step 分配1张RTX4090。原例没有 loss/backward/optimizer 训练轨迹或明确性能阈值，不增加训练及 L4 结论。运行时 PR3 保持 Draft：248766.5 因导入路径导致结构测试收集失败，248905 接续结构、CUDA core 和 smoke 缺项。默认固定版本及完整 C 组目标保持未完成。复用切换 L1 不重复计数，本批新增1项L2和1项BF16 L1。

[Evidence / 证据](c-switching-l2-bf16-cuda-20261208.json) · [Comparison](../../tools/unit_swift_switching_cuda/compare_switching_l2.py) · [Original CUDA fixture](../../tools/unit_swift_switching_cuda/run_gpu_fixture.py).
