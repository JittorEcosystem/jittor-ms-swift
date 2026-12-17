# Extra-state：两项原 classifier CUDA L2 通过

[中文](c-extra-state2-l2-cuda-20261208.md) · [English](c-extra-state2-l2-cuda-20261208.en.md)

独立原生 PyTorch 248474.0/.1 在 qh04、Jittor 248865.3/.4 在 qh06，各使用 1 张 RTX 4090。两个官方原例 setup/call/teardown 均通过；原比较操作数为 cuda:0 float32，候选 fallback 始终为零。双后端独立捕获原例两侧的 2×768 classifier 张量：形状和精度相同，值均有限且为 2，跨框架 array_equal 严格逐值相等。证据保留 NPZ、原报告及设备轨迹哈希。

L2 结论仅覆盖原 classifier 保存／重载断言。原例没有模型 forward、loss、backward、优化器或训练恢复轨迹，梯度／训练 L3 不适用；没有性能阈值，L4 不适用。保留原 CPU safetensors 序列化和模块卸载，不扩展为全模型输出或文件 I/O 全 GPU 结论。

候选实际源码为 1da1b1c5e1b572493fd71e52b61f7ff863c2e98a，与 recipe 声明的 2656f4954c50a72e751c86ab014083036d97bcd0 区分。默认固定版本与完整 C 组目标仍未结项。复用此前 L1，本批新增两项适用 L2，L1 不重复计数。ViT 数值验收继续开放。

- `tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_extra_state_dict`
- `tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_modules_to_save`

[Evidence / 证据](c-extra-state2-l2-cuda-20261208.json) · [Capture](../../tools/unit_extra_state_cuda_l2/run_extra_state_l2_fixture.py) · [Comparison](../../tools/unit_extra_state_cuda_l2/compare_extra_state_l2.py).
