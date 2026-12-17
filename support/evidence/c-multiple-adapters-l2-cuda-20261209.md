# Swift 多适配器：原例全部 CUDA 状态独立对照

[中文](c-multiple-adapters-l2-cuda-20261209.md) · [English](c-multiple-adapters-l2-cuda-20261209.en.md)

ff512877的test_swift_multiple_adapters未修改原例在原生Step251409.0与候选Step251417.4各阶段全部通过，各使用1张RTX4090。保留120次原isclose的两侧完整实际精度操作数：240组独立float32状态操作数的数值字节SHA256全部相同，候选fallback始终为0。候选实际源码为c78fb259437ad0a6d1dcef35aa9b701aa3c60271。

保留完整原SbertConfig模型、deepcopy、query/key/value LoRA、feed_forward_chunk Adapter、保存路径、适配器选择及重载断言。在原序列化前，将全部120个原断言涉及的LoRA/Adapter状态对齐到原生实际初始化值；重放写入真实base_model命名参数，并确认状态已保留这些值。原生捕获与候选重放源码分别留存。数值范围覆盖原例全部适配器状态操作数；原例没有基础模型前向、梯度、优化器轨迹或性能断言。

home配额故障期间，结果先写入计算节点独占目录；18个文件在作业释放前完成流式归档和SHA256复核，归档及确认Step均未请求GPU。父作业和实际原例Step的最终退出码均为0。复用已有L1且不重复计数，新增1项L2，将原有CPU验收节点转入GPU栏：C组现为GPU24项、CPU64项，合计88/101；原CPU证据保留，总验收节点不重复增加。完整C组GPU目标与运行库发布仍未完成。

`tests/tuners/test_swift_base.py::TestSwift::test_swift_multiple_adapters`

[Evidence / 证据](c-multiple-adapters-l2-cuda-20261209.json) · [Capture](../../tools/unit_multiple_adapters_cuda_l2/capture/run_gpu_fixture.py) · [Replay](../../tools/unit_multiple_adapters_cuda_l2/replay/run_gpu_fixture.py) · [Comparison](../../tools/unit_multiple_adapters_cuda_l2/compare.py).
