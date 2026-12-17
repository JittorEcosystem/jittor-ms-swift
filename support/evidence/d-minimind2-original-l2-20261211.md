# D 组 MiniMind2：原冻结提示完整 CUDA L2

官方节点 `tests/test_align/test_template/test_llm.py::test_minimind`，MS-Swift 4.5.2，固定 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。模型为 `gongjy/MiniMind2`，revision `7f766192e51e906828bf982f54d5cf0537f6c69e`；原 FP16、25-token 冻结提示和 0.01/0.01 预算保持。

候选 `255838.1` 使用 1 张 RTX 4090，完成全部 16 层前向。6,400 个最后 token logits 全部有限，并与独立 Native `242345.0` 逐位一致；最大绝对差 0，越界 0，Flash 前向 16 次，fallback 0。候选与 Native 数组文件 SHA 均为 `1eeccc44842eff42cb1630afa1a6c059586cb38e3f8b27613fd98f60a5705505`。

原官方 pytest 功能阶段复用 Native `242260.0` 和 Jittor `243323.0`：各 1 passed、0 failed、0 skipped，146 个参数均在 cuda:0，原 Swift/Jinja 响应相等断言通过。原模块重写可见设备字符串；实分配及实际参数设备证明仅使用一张卡。原例不训练，L3 不适用；没有要求性能阈值，L4 不计。L2 仅覆盖已指定的原 25-token 提示。

此次任务私有核心修复统一 CUDA FP16/BF16 SiLU 的 FP32 opmath 计算与末端舍入，补齐稳定导数及 FP32 autocast 边界，并让 C++ 模块快捷入口遵守同一协议。57 项实际 CUDA 回归通过，其中 18 项原冻结输入的函数、模块和重复调用均逐位对齐。沿用已验证的 768 列 RMS 和固定源码官方 FlashAttention。模型、输入、精度和阈值均未缩减。私有注册别名、依赖、核心补丁与构建条件均属于此记录的适用范围，不授予默认安装或其他提示信用。

旧 1/6400 失败及第一轮梯度/autocast 失败保留；未将诊断结果计为整节点通过。完整节点在本次实际 L2 通过后登记一次。

[机器可读验收](d-minimind2-original-l2-20261211.json) · [本次核心差异](d-minimind2-silu-unified-20261211.patch)
