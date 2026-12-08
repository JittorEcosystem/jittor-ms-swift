# B 组 OpenCompass ARC-c 官方原例验证

[双语证据与验收边界](../support/evidence/b-eval-llm-original-cuda-20261208.md) · [去重验收统计](validation.md#fully-accepted-unit-tests)

固定 ff512877 的 `tests/eval/test_eval.py::test_eval_llm` 在独立原生 PyTorch 与 Jittor 修复分支上各使用一张实际 RTX 4090，通过原官方 pytest。原模型、transformers/OpenCompass 后端和 10 条 ARC-c 样本保留；两侧各有 10 条非空预测、10 次 API 成功响应，准确率均为 80%。Jittor 模型服务子进程的实际模块、设备与 loaded core 已取证。此单个节点的 L1 流程及限定任务结果通过，不声称张量 L2、完整数据集质量或其他安装版本通过；原例 L3/L4 不适用。旧失败及原始日志仓外留存。
