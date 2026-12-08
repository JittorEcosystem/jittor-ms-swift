# B 组 InternVL2 视觉模板官方原例验证

[双语证据与验收边界](../support/evidence/b-internvl2-original-cuda-20261208.md) · [去重验收统计](validation.md#fully-accepted-unit-tests)

固定 ff512877 的 `tests/test_align/test_template/test_vision.py::test_internvl2` 在独立原生 PyTorch 与 Jittor 修复分支上各用一张 RTX 4090 通过原官方 pytest。原模型、猫图、四次推理和同侧重复回答断言保留。此单个节点的 L1 通过；不声称跨后端张量 L2 或默认安装支持。原例 L3/L4 不适用，旧失败及原始日志仓外留存。
