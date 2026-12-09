# BF16 LoRA injection CUDA 原断言与独立 L2

固定 Swift ff512877 的 `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_injection_bf16`，独立原生 PyTorch 2.11.0+cu130 与候选各在一张 RTX 4090 上通过未修改的官方原断言，包括保存/重载 logits 和 LoRA 状态。完整原模型、BF16、输入和算法保持不变。官方实测精确源码已公开为 [6a267ebe](https://github.com/King-Wood-Shen/jittor/commit/6a267ebeaf975cc70c08ad29a793c4a7a37eb65e)；最终 [df5e70d0](https://github.com/King-Wood-Shen/jittor/commit/df5e70d02b30263bc8babf099a923ccd6b33f9da) 仅新增前向精度快照及局部原生反向作用域，前向计算和生成 CUDA 已核对一致，变更后的反向另行实测。

两端 FP32 matmul 为 highest，matmul/cuDNN TF32 均关闭。原生 BF16 使用 cuBLASLt，禁用 reduced precision 与 Split-K；候选显式完整 FP32 归约，其 Lt 前向选择不分割 K 的允许子集。额外独立 L2 按已确认的 BF16 dtype 容差 rtol=0.016、atol=1e-5 验收，146/146 组完整原始操作数通过，最大绝对差 0.0009765625；该容差没有改写官方原断言。

完整已适配模型的 275 个参数/buffer 状态条目（203 个基础模型条目、72 个 LoRA 条目） 在初始化及重载对照中一致，仅重放 72 个原生真实可训练初始化张量。实际比较张量均为 CUDA，候选 fallback 0→0。最小修复覆盖 CUDA BF16 LayerNorm 的 FP32 定序统计、Softmax 的 FP32 exp/归约，以及显式 full reduction、有 bias 的可微 Lt Linear；后者保留原生梯度规则并捕获前向精度，避免后续全局开关改变延迟 backward。

对应回归为：20 项原生路由/梯度掩码/独立梯度/HVP、11 项 Torch 精度策略、231 项 Torch core 通过，结构检查 1582 通过/2 跳过。延迟 backward 的 dx/dw/db 与独立参考零差；正常退出和实际新 Function 内注入 Python 异常后，精度和真实前端 ContextVar 均恢复。异常探测不代表 CUDA 错误注入；梯度/HVP 回归不扩大为本官方推理用例的 L3。28 项 FP16/FP32 生成 CUDA 对照逐字节一致，此静态证据不计数值或性能通过。

C 组 101 个正式标识已逐项重审：适用 GPU 33 项均完成适用阶段，另有主机逻辑 63 项沿用原证据、5 项官方跳过，去重验收 96/101。清单外 device-map 静态条目未被原始收集，不加入分母。此前 BF16 原断言、L2 和延迟梯度的失败原件全部保留；本结果仅覆盖公开精确源码及此配置，全库 smoke 与默认安装 pin 不因此改记通过。原例没有 L4 门槛，本页不作性能结论。

[结构化摘要](c-bf16-injection-l2-cuda-20261209.json) · [实测 fixture](../../tools/unit_precision_cuda_l2/bf16/run_gpu_fixture.py) · [原件对照器](../../tools/unit_precision_cuda_l2/bf16/compare.py) · [复现边界](../../tools/unit_precision_cuda_l2/bf16/README.md)
