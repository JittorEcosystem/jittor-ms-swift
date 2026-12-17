# NEFT-LoRA CUDA 数值对照与负向 API 原断言范围

[中文](c-neft-l2-api-cuda-20261209.md) · [English](c-neft-l2-api-cuda-20261209.en.md)

NEFT-LoRA在原生Step251366.0和候选Step251368.3按ff512877未修改原例通过，各使用1张RTX4090。154组原始操作数独立对照全部通过：10组完整embedding操作数满足rtol=1e-5、atol=1e-8，144组完整状态操作数的实际精度数值字节哈希完全相同。embedding最大绝对差为0。双端复用精确固定基础资产，并重放2份原生实际生成的NEFT噪声及72个原生LoRA初始化张量；保留形状、精度、噪声边界、算法和原正反断言。候选实际源码为c78fb259437ad0a6d1dcef35aa9b701aa3c60271，fallback始终为0。

复用save_to_peft_mix与save_to_peft_param已有GPU原例通过证据：原生Steps247100.2／.3，候选Steps247110.3／.4，每Step使用1张RTX4090，候选实际源码1da1b1c5e1b572493fd71e52b61f7ff863c2e98a。这两项仅有API控制流断言，数值、梯度、训练轨迹与性能阶段不适用。原例的宽泛异常处理会捕获自身失败断言，因此证据仅证明原控制流完成和GPU模型准备；不独立证明转换确实被拒绝，也不证明具体异常消息。

新增1个总验收节点，并将2项由CPU转入GPU：C组现为GPU23项、CPU65项，合计88/101。设备转移不增加总验收数量。将已有CUDA L1证据归入分类且不重复计数，数值L2仅新增1项。完整GPU目标与运行库发布仍未完成；没有增加梯度、优化器轨迹或性能声明。

`tests/tuners/test_neft.py::TestNEFT::test_neft_lora`  
`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_mix`  
`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_param`  

[Evidence / 证据](c-neft-l2-api-cuda-20261209.json) · [Fixture](../../tools/unit_neft_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_neft_cuda_l2/compare.py).
