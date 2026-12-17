# Part：CUDA 权重与切换数值独立对照

[中文](c-part-l2-cuda-20261209.md) · [English](c-part-l2-cuda-20261209.en.md)

ff512877精确原例在原生Step250347.0与候选Step250511.3的各阶段全部通过，各使用1张RTX4090。保留11次原isclose比较的两侧实际操作数：768x768 Part权重和10组logits。22组独立CUDA float32操作数在rtol=1e-5、atol=1e-8下全部通过，最大绝对差为4.76837158203125e-07。双端基础模型来自同一固定StructBERT资产revision561c9b4cb4926a6f65d9d50c27ae4d8da7e31912；原例将第一个query的Part权重明确设为全1。新增随机适配器不参与被断言的前向数值：后加入的LoRA仅在所有数值前向断言结束后激活。

保留原状态字典字符串相等、可训练标记、正反比较、权重保存、meta／CPU卸载和适配器激活断言。参与原断言的操作数驻留CUDA，非活动参数继续遵循原CPU／meta生命周期；候选fallback始终为0。实际源码为c78fb259437ad0a6d1dcef35aa9b701aa3c60271，与recipe声明的2656f4954c50a72e751c86ab014083036d97bcd0区分。

复用已有L1，新增1项L2。原例没有loss/backward/梯度断言、优化器轨迹或性能要求。运行时PR3仍为Draft，默认固定版本及完整C组目标继续开放。

`tests/tuners/test_swift_base.py::TestSwift::test_part`

[Evidence / 证据](c-part-l2-cuda-20261209.json) · [Fixture](../../tools/unit_part_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_part_cuda_l2/compare.py).
