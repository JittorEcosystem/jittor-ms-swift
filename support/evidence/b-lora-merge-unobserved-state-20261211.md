# B 组 LoRA 合并原例：无训练观察钩子的保存状态复验

固定 MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 `tests/export/test_quant.py::test_lora_merge_export_minimal` 在 `255404.1` 使用一张实际 RTX 4090 完成原 pytest：1 passed、0 failed/error/skip；Job 与原例 Step 均 COMPLETED、退出码 0。原 Qwen2-0.5B、Alpaca 中文数据 #20、两步训练、batch/accumulation 1、save_steps 2、split .01、LoRA 合并导出及 max_batch_size 2 推理均保留。此函数没有固定文本、跨后端数值或恢复训练断言。

候选是未发布的源码树 `8e831399d3b3b4f240f81723b9c08f1807b4a418`，loaded core 为 `c617485b5dd077fc5172dcf8fc88263999b7b768abdbd14e2555a55aa5d73e2c`，fallback 为 0；不是可安装发布 commit。入口仅路由精确私有资产并检查源码、依赖和设备；没有训练步观察器、Python profile/trace 钩子或运行时数学替换。77 个归档文件共 1,058,926,177 字节逐项 SHA 核验，包括原 JUnit、adapter、完整合并权重、optimizer/scheduler/RNG 及原推理结果；一条非空回复为 554 字符。大文件和原始回复均在仓外保留。

原例退出后，独立受限 NumPy 读取器核对 336 项优化器状态：全部 step=2；336 组 exp_avg 与 exp_avg_sq 均有限、非零，scheduler last_epoch=2、_step_count=3、最终两组学习率为 0，trainer global_step=2。读取前后原件 SHA 不变。历史 `234003.0` 保存状态的 330 项 step=2、6 项 step=1 仍保留；本次无观察钩子的原例未复现该缺口。两个源码包存在多项修复，此结果不能单独归因于延后 DataLoader 预取，也不能证明 Native 动量一致。

这仅复验已有 L1 并补齐保存状态组件证据。历史 Native `233605.0` 与候选 `234003.0` 的 L1 不重计；L1 聚合、L2/L3/L4 和完整节点计数均不变。L2 数值、恢复训练 L3、Torch 文件互操作性和默认安装均未认证。`255404.5` 是 0GPU 元数据查询无法访问 GPU 的失败，原例未失败；随后从原作业采样文件读取设备证据，没有重跑原例。详见[机器回执](b-lora-merge-unobserved-state-20261211.json)及[验证摘要](../../docs/validation-b-lora-merge-unobserved-state-20261211.md)。[English](b-lora-merge-unobserved-state-20261211.en.md)。

## 独立的两步训练对照

两端采用固定原例中的 SftArguments、Qwen2-0.5B、中文 Alpaca #20、Transformers 4.56.2 和 PEFT 0.17.1。PyTorch 280799.0 在 cscg-qh13 用时 27 秒，[Jittor 280803.0](https://github.com/King-Wood-Shen/jittor/commit/d3d164c798659cf342ec3d578a787483d8fe5630) 在 cscg-qh04 含编译共 1617 秒，各使用一张 RTX 4090。

两端均在第一步训练前设置 CUDA 种子 42。候选同步 336 个初始可训练张量，回放两批输入。复制前两批的输入 ID、标签及注意力掩码均已一致。初始 4399104 个参数值完全一致，两步均得到全部 336 个梯度，逐步词元准确率相同，候选零回退。

| 步 | PyTorch 损失 | Jittor 损失 | 梯度相对误差 | 零值位置差异 | 更新后参数相对误差 |
|---|---|---|---|---|---|
| 1 | 0.99423546 | 0.99423546 | 2.463% | 4 | 0.118% |
| 2 | 2.07731032 | 2.07665801 | 5.153% | 6 | 0.142% |

相对误差取全部差值拼接后的欧氏范数除以原生参照范数。末步保存的 672 个优化器矩数组按槽位比较均有差异，槽位比较本身无法验证参数身份。本次只诊断训练过程，未重复合并或推理，也未验证续训。L2 未通过。

| JSON | SHA-256 |
|---|---|
| PyTorch | `4190e07431cd0bc6d5c950fc02d969e2a41f8ed7d104c12c876baec4a534ca24` |
| Jittor | `f16970c80c69e4a6c1900ad682b0c7c8ebb6ef4cb14c35450f37d8e9808b7e6e` |
| Comparison | `25875fb6ceea02a095a67559e59354a62d2642387107a08638d17c05e2c1873b` |

## 固定初值与输入的首批反向传播

Jittor 2.0.2（d52d5b4e8）、Transformers 4.56.2 与 PEFT 0.17.1 在 285026.0 使用 cscg-qh04 的一张 RTX 4090（物理卡 1），耗时 1507 秒，后端回退为零。回放载入 280799.0 的 336 份可训练参数初值和首批输入，并在训练步前将 CUDA 随机种子设为 42。覆盖前，输入词元、标签和注意力掩码已相同。序列长度为 140，计入损失的词元为 93 个。

两端损失均为 0.9942354559898376，336 份梯度逐位一致。另以 284034.0 的原生观测为参照，末层 V 投影、MLP 下投影和最终归一化的 27 份前向与反向数组均一致。本次在第一次优化器更新前停止。第二批、参数更新与优化器状态仍待核验，训练 L2 保持待验收。

- 284034.0 JSON SHA-256 `a1e798f0d52834f6e85e9948b16b602d64c0bc0b9a2ee4baec5b122062aae15f`
- 285026.0 JSON SHA-256 `0ca04a86ffa2b53d529d312a075458ef68bd48adf2b116d8230877cd5ebbeb78`
