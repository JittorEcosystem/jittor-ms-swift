# InternVL3.5-HF 原配置完整推理 L2

固定 MS-Swift `ff512877` 的 `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf`、模型 `OpenGVLab/InternVL3_5-1B-HF`。候选 **265176.0** 在 qh06 使用 **1 张 RTX 4090**，COMPLETED/0，17分18秒；三个附加元信息 Step 使用0 GPU。复用原 L1 `259309.5`、Native 原文本 `253447.0` 与完整数值 `263935.0`，没有重跑已过参考。

**限定源码的完整推理 L2 通过。** 原图片、提问、BF16、生成上限、默认 attention 与官方 SDK/HF 文本相等断言保持。无观察器完整生成、return-only 控制、root capture 的全文及返回 IDs 一致，并与 Native 相同。SDK/HF 各87次原始 forward，覆盖151936词完整 logits；分别349/350个输入、输出及返回数组通过既定 `atol=.01, rtol=.01`，最大绝对差均为0。独立验收重读两端全部数组 SHA、shape、dtype、输入轨迹及 SDK 返回映射，未强制参考 token。

753个实际 CUDA BF16 参数、1060897792个元素逐项匹配原 checkpoint；pure、numeric 与 Native 参数值摘要一致。两条原 FP32 RoPE[64] buffer 保留且非零，与 Native 的最大差不超过3e-11，未替换 buffer；本条不声称 inv_freq 逐位相同。零回退。峰值分配2744140800 B、保留2790260736 B，仅作调度记录，不授 L4。

首因是公共 FA2 参数准备先归一化负窗口，再判断因果标志，令原因果请求误入 local kernel。修复仅将因果判定移到窗口归一化前，源码 tree `b464010609a6f1232cbdd8dfa8239fdf98b09a55`，实际 GPU core SHA `0fceacb2380a7652858c602d4321c21bc9335725e4f9064337456e649e81b00d`。真实 Q/K/V 重放原10471个差异元素全部与 Native 逐位相同，实际采集到的 causal tile64×64 kernel 一致；这些诊断不另计官方通过。正常构建保留原数学策略，没有新增算术覆盖。

仅增加该精确节点一个 CUDA L2 阶段；L1不重复增加，完整节点、L3/L4与默认安装计数不变。私有核心源码尚无已发布可安装 commit，不认证默认 pins；KV内部与全部外部pointer写入未逐项认证。旧失败完整保留，日志、数组、模型和缓存留仓外。见[结构化验收](b-internvl35-hf-original-l2-20261215.json)。

## 2026 年 12 月 17 日完整验收复核

原 L1 Step `259309.5` 的 JUnit 记录为 1 项通过、0 跳过，SHA256 为 `2d8b6f9ae0c3e6d91c103ad226b2b3bca42145b5e97aaec48d9578225ba9bf64`。L2 Step `265176.0` 在单张 RTX 4090 上完成，回退次数为零。复核原生回执、候选纯推理与数值回执、SDK 和 HF 对比文件及独立结论，六项 SHA256 均与[结构化证据](b-internvl35-hf-original-l2-20261215.json)一致。

原例只检查推理回复是否一致，不涉及训练，也未规定性能阈值，L3 和 L4 不适用。[完整验收清单](../accepted-unit-nodes.json)将该节点计入已测配置的 CUDA 完整验收一次。沿用原 L1 和 L2 计数，默认安装仍未认证。
