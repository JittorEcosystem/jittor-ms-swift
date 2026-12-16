# NoInit、CPU MT 与 CUDA Dropout 源码发布（2026-12-16）

[核心 PR19](https://github.com/King-Wood-Shen/jittor/pull/19) 已合入 cuda，提交 `ece4bfbc079a8f5e2b2c6b0b827ae1625b115234`、tree `8236269bea07f4d8023104756beb7d27c9161b0f`。42 个变更文件已回读，运行时与冻结 CPU 执行树 a38d 逐字节一致；正常 core/compat 四包及真实基线成员比较通过，24 个新增或修改的运行时成员与源码相同，没有删除 wheel 成员。

本批只发布公共 Torch 构造器 NoInit、显式 CPU MT/Fisher–Yates 和连续 FP32 CUDA Dropout 的限定修复。复用 268269.0 的 336 份原初始化值、269209.0 的 32 项 CUDA 与真实激活/梯度/RNG 证据，以及 269539.0 的首个 Dropout 原模型前缀；三项均为单卡，适用范围分别保留。其他 Dropout dtype/layout 与 Native Jittor 默认路径未获额外数值保证。

两次原整套 smoke 失败均保留：Native 原 1F/4631P 与 Torch 原 21F/5392P。新增真实 CPU probe／声明元数据补缺通过；适配器 fixture 只更新已移除的私有类依赖，原 21 个测试方法与断言 AST 不变并全部实际通过，adapter 生产未改。没有单次整套全绿声明，没有通用 CUDA 数值矩阵通过声明，也不把 fake fixture 计为 Tensor/device 证据。

源码发布不等于默认安装或整模型验收：下游默认 core/compat 锁定仍为 4b92e2e，相关依赖版本未改。完整训练、合并导出与候选首次更新仍有缺项。本批新增完整官方节点、唯一 L1、完整 L2/L3/L4 均为零，既有通过只按原适用范围复用。

[JSON](./b-lora-noinit-mt-dropout-core-published-20261216.json) · [Prefix](./b-lora-firstdropout-prefix-accepted-20261216.md)
