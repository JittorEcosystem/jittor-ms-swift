# Part：CUDA 原例激活与 meta 恢复通过

[中文](c-part-cuda-20261208.md) · [English](c-part-cuda-20261208.en.md)

固定 MS-Swift 4.5.2 ff512877。原生 247126.0 在 qh04、候选 248458.4 在 qh17，各分配 1 张 RTX 4090。setup/call/teardown 均通过，双端各执行 11 次原始 CUDA 张量比较，候选 fallback 为零。仅显式放置初始、注入、重载模型和输入到 CUDA，保留原源码、精度、算法和断言。原 CPU／meta 卸载及磁盘恢复路径保留。

此前候选在原 meta 再激活路径失败。共享 Jittor/compat 增加真实无存储 meta 及 Module 移动语义；随后定位到继承的 dict.update 绕过参数注册表回写函数，导致批量恢复未替换 Module 参数。共享注册表已修复批量回写。248458.3 的 6 项 CPU／CUDA 定向回归通过后，执行官方原例并通过。

候选实际源码为 `0de4584ce2be7d824ab7494333fec8ecfdf5f335`，recipe 声明为 `2656f4954c50a72e751c86ab014083036d97bcd0`。本批发布包含原持久化及数值断言的限定 L1 证据；独立跨框架逐值 L2 尚未建立，不声明优化器／训练／恢复 L3 或 L4。共享运行时公开落地和默认 pin 验收仍未完成，完整 C 组目标保持未完成。

`tests/tuners/test_swift_base.py::TestSwift::test_part`

[Evidence / 证据](c-part-cuda-20261208.json) · [CUDA fixture](../../tools/unit_part_cuda/run_meta_restore_diagnostic.py).
