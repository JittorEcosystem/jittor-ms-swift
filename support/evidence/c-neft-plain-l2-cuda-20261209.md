# 普通NEFT：完整CUDA操作数独立对照

未修改的官方test_neft在CUDA通过，保留原预训练Bert模型、精度、embedding输入、NEFT hook、保存重载及全部断言，基础资产完整状态精确匹配。捕获原生原hook的实际噪声，保留原uniform调用后重放；未用任意共享随机种子替代。

2次原allclose和398次原isclose共800组完整、实际精度操作数，独立对照全部通过。状态isclose操作数的数值字节哈希相同，原始allclose操作数通过预声明rtol1e-5/atol1e-8，候选fallback为0。原例没有梯度、优化器轨迹或性能断言。

复用既有CUDA L1且不重复计数，新增1项L2。C组现为GPU27、CPU64，唯一验收91/101；仍有6项适用GPU数值缺项，完整运行库发布仍未完成。

[Evidence / 证据](c-neft-plain-l2-cuda-20261209.json) · [Fixture](../../tools/unit_neft_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_neft_cuda_l2/compare.py)
