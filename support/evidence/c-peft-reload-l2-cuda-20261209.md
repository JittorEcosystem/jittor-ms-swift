# PEFT LoRA reload：独立 CUDA 数值验收

[中文](c-peft-reload-l2-cuda-20261209.md) · [English](c-peft-reload-l2-cuda-20261209.en.md)

ff512877 精确原例在原生 Step249628.0 与候选 Step249716.3 的各阶段全部通过，各分配1张RTX4090。原例检查72个LoRA张量，不检查随机基础模型权重。候选按同名、同形状、同精度及相同SHA256重放原生真实72参数LoRA初始化。原断言两侧的144组实际操作数在rtol=1e-5、atol=1e-8下全部通过，最大绝对误差0。原算法、FP32精度及断言保持不变，参与比较的操作数均为CUDA张量，候选fallback始终为0。

候选实际源码为c78fb259437ad0a6d1dcef35aa9b701aa3c60271，与recipe声明的2656f4954c50a72e751c86ab014083036d97bcd0区分。本项验收原适配器转换、保存和恢复数值，不扩展到基础模型RNG序列或训练。原例没有loss/backward/optimizer或性能要求。复用已有L1，新增1项L2；该已接受CPU节点移入CUDA，C组总接受数不增加。运行时PR3保持Draft，CUDA core/smoke、默认固定版本及完整C组目标继续开放。

`tests/tuners/test_peft.py::TestPeft::test_lora_reload_by_peft`

[Evidence / 证据](c-peft-reload-l2-cuda-20261209.json) · [Fixture](../../tools/unit_peft_reload_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_peft_reload_cuda_l2/compare_reload_l2.py).
