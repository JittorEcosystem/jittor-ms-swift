# FP32 LoRA injection 与 ViT ResTuning CUDA L2

固定 Swift ff512877、实际测试的公开 Jittor 851c9577 源码，独立原生 PyTorch 与 Jittor 各在一张 RTX 4090 上执行未修改官方原断言。保留完整原模型、dtype、算法、输入、保存重载和两种 ResTuning 配置。两端 FP32 matmul precision 为 highest，matmul 与 cuDNN TF32 均关闭；新增独立 L2 使用事先确认的 PyTorch 2.11 FP32 默认容差 rtol=1.3e-6、atol=1e-5。

- `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_injection`：146 组原始 logits/LoRA 状态操作数全部通过，最大绝对差 9.5367431640625e-6。重放原生真实的 72 个可训练初始化张量，其余计算独立执行。
- `tests/tuners/test_swift_restuning.py::TestSwiftResTuning::test_swift_restuning_vit`：两种 ResTuning 变体的 4 组原始 logits/状态和操作数全部通过；logits 最大绝对差 1.6689300537109375e-6，状态和最大绝对差 1.52587890625e-5，并通过上述相对/绝对容差。完整基础模型哈希与三次原始 ones(1,3,224,224) 输入完全一致，每种变体只重放 96 个新增参数的真实随机初始化。

真实比较操作数位于 CUDA，候选 fallback 为零。复用已记录 L1，仅新增两项 L2；无梯度、优化器或性能验收扩展。C 组为 GPU 32、主机逻辑 63，唯一验收 95/101，5 项官方跳过，1 项 GPU 未完成。

BF16 LoRA injection 在新协议重测时，候选保存前后 logits 未通过官方第 172 行原始 allclose，仍未验收。批准的额外 dtype 容差不适用于改写此原断言。此前默认精度与旧统一容差下的失败记录均保留；不外推当前默认 runtime pin、整个运行库或其他模型/精度。

[数值摘要](c-approved-precision-l2-cuda-20261209.json) · [LoRA fixture](../../tools/unit_precision_cuda_l2/injection/run_gpu_fixture.py) · [LoRA comparison](../../tools/unit_precision_cuda_l2/injection/compare.py) · [ViT fixture](../../tools/unit_precision_cuda_l2/vit/run_gpu_fixture.py) · [ViT comparison](../../tools/unit_precision_cuda_l2/vit/compare.py) · [PyTorch 2.11 tolerance reference](https://docs.pytorch.org/docs/2.11/testing.html#torch.testing.assert_close)
