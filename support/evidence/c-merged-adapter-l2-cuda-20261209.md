# MergedLinear 与 Adapter：共享初始化 CUDA L2

[中文](c-merged-adapter-l2-cuda-20261209.md) · [English](c-merged-adapter-l2-cuda-20261209.en.md)

独立原生 Steps249055.0/.1 与候选 Steps249113.3/.4 各使用1张RTX4090。两个精确原例的各阶段全部通过。原生捕获原始可训练适配器参数（MergedLinear为72个、Adapter为48个）；候选在原适配器前向前，按精确同名、同形状、同精度及相同产物哈希重放，双端使用同一固定StructBERT资产版本。14组原始操作数均为有限CUDA float32，在rtol=1e-5、atol=1e-8下通过，最大绝对差为1.430511474609375e-06。原正反allclose断言、激活／停用／重启及合并行为保持不变，候选fallback始终为零。

候选实际源码为1da1b1c5e1b572493fd71e52b61f7ff863c2e98a，与recipe声明的2656f4954c50a72e751c86ab014083036d97bcd0区分。本结论为原前向行为的限定L1/L2。原例没有loss/backward/梯度断言、优化器或训练恢复轨迹，也没有性能阈值。复用既有L1不重复计数，新增两项适用L2，不扩展为RNG序列、默认固定版本、训练或性能通过。运行时PR3仍为Draft，完整C组目标保持未完成。

- `tests/tuners/test_merged_linear.py::TestMergedLinear::test_swift_lora_forward`
- `tests/tuners/test_swift_base.py::TestSwift::test_swift_adapter_forward`

[Evidence / 证据](c-merged-adapter-l2-cuda-20261209.json) · [Fixture](../../tools/unit_merged_adapter_cuda_l2/run_gpu_fixture.py) · [Comparison](../../tools/unit_merged_adapter_cuda_l2/compare.py).
