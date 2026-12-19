# Qwen2.5 分类原例的完整更新修复验收

范围仅为 [MS-Swift 4.5.2 `ff512877` 的 `tests/train/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py#L14) 在记录的任务局部 CUDA 环境中的原例。本记录授予 L1/L3；[机器可读证据](a-cls-llm-prefetch-fixed-20261209.json)保存源码、观察器、状态和输出哈希。L2 与默认依赖环境未认证。

候选沿用已发布的 [Jittor 源码 `20a684b2`](https://github.com/King-Wood-Shen/jittor/commit/20a684b22332f1909e89b0ac3b0a485d46274238)，基于 `14ddb23e`，仅复用已有公共单 worker 预取修复 `e3304d0b`。本批没有新增生产运行时或数学改动。原测试和断言保持不变；只读观察器记录 Trainer 状态与实际推理调用。独立原生原例 `239252.0` 直接复用。

| 验收项 | 已核实事实 |
|---|---|
| 原始执行 | `251900.0`，cscg-qh15，1 张 RTX 4090、8 CPU、64 GiB；原 pytest 1 passed；正式 Step、根作业及 derived exit 均为 0:0 |
| 完整更新 | 248 次更新、990 个 microstep；全部 393 份状态逐步对应 global step；训练入口梯度开启，准备后的训练张量在 cuda:0 |
| 保存 | checkpoint 50/100/150/200/248；每处 393 份 adapter 有限，保存的优化器步数匹配；规定比较边界内 393 份 adapter 改变 |
| 原推理 | 20 条结果、20 次实际 CUDA 推理事件；模型参数及返回张量在 cuda:0，fallback 0 |
| 显存采样 | 1388 个整卡采样，峰值 7124 MiB；仅用于排程，不作为同步性能结论 |

保持原 Qwen2.5-1.5B-Instruct、JD 分类 #2000、LoRA、batch 2、梯度累积 4、一轮与 save_steps=50。checkpoint 50 到 248 的全部 393 份 adapter 改变。最终 20 条验证消息、标签和分类预测与归档原生结果一致；两侧初始状态、训练 batch 和轨迹未匹配，原生 Transformers 4.48.3 为 247 步、候选 4.56.2 为 248 步，不能由最终分类一致授予数值 L2。

旧 `246783.0` 在 step 50 后停滞的原件保留。`251823.0` 原函数返回成功，但附加观察器失败：PEFT BaseTuner 直接调用裸模型 forward，绕过其 __call__ hook。`251877.0` 诊断证明裸模型 hook 为 0、最终 PEFT hook 和 CUDA logits 各 20 次，并逐字段复现旧输出。正式成功复测仅将只读采证点放在最终 PEFT 模型和实际 logits 解码入口；失败与诊断作业不计原例通过。

L4 仍待独立同步性能验收；耗时与显存采样不计性能通过。

不认证仓库默认 pin、整库、其他模型或多 worker，不代表全部官方清单完成。复用的更广 core 套件先前为 1574 通过、6 失败、4 跳过，后续仅重验 manifest/layout，未重跑或认证完整套件。原始日志、模型、完整初始状态哈希和 checkpoint 在仓外保留。详见[验收页](../../docs/validation-a-cls-llm-prefetch-fixed-20261209.md)。

## 归档适配器对照

原生 239252.0 在第 247 步结束，候选 251900.0 在第 248 步结束。下表仅比较双方共同保存的步数。 各对张量名称和形状一致，数值有限。候选逐张量哈希与训练回执一致。相对误差为差值二范数除以原生二范数。步数相同无法证明初值和输入顺序一致，训练 L2 仍待验收。

| 步数 | 有差异的张量 | 相对误差 |
|---:|---:|---:|
| 50 | 393/393 | 1.414692 |
| 100 | 393/393 | 1.414779 |
| 150 | 393/393 | 1.415100 |
| 200 | 393/393 | 1.415057 |

SHA-256 (Native / Jittor)

- 50 · `e2dd005155c0d945300ff506a291d7b393169182c83a382edb3b243e539d76d2` / `553239f4b3b7613c60294b37ba38b7b76396c28312c9e2083c342f8202be14e1`
- 100 · `8565c4666dd316202d2e144ab2ea1dbb9c8f99729183f1d577a034b39d67df72` / `3c3a15ba5bb5356904d2ff063e00b3a58992dcafa13f6c6f7cee39b82e6c1d65`
- 150 · `a3ae41780b531c076a202f9f6b81ccde2ef04120ff5b4af4d9692aef6089db27` / `7d17c2b0acab9c9f3a8d3242e7239be524b66dd4e271167848f733de759be89e`
- 200 · `8f51e8795924650f528cfb7fc6a9c32e2c40bf9fcc4986dc7825b69a46d9c068` / `6b61e5a196043096aff5240f1d9c9ab6f9cd6b068346cb35122236c2855d0ba5`
