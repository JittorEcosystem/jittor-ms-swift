# 在线服务评估：两条 GSM8K 提示的 CUDA 数值对照

[固定官方示例目录](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url) · [验证记录](../validation.md#examples-eval-eval-url)

## 已核实的选定范围

- 模型：公开 Qwen2.5-0.5B-Instruct，BF16；Swift [`ff512877`](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 `qwen2_5` 模板。
- 输入：两条固定公开 GSM8K 用户提示。候选与独立原生 PyTorch CUDA 参考使用相同的模型权重、token IDs 和 attention mask。
- 实际工具：任务局部 `l2_official_qwen25_r105.py` 数值比较器，由任务局部 Slurm shell runner 调用。该运行器未收录本仓；机器专属完整命令与原始日志仓外留存，本文不将仓内命令冒充原执行命令。
- 断言：逐元素 logits 使用原 `atol=0.01, rtol=0.01`，两个输入全部位置 argmax 相同；候选启动阶段与正式阶段均检测零 fallback，正式阶段完整缓存根一致性检查通过。
- 结果：候选、独立参考、比较器均退出 0；两条输入全部 logits 与 argmax 完全一致，最大绝对差均为 0；正式阶段 0 失败、0 跳过。计算使用一张 NVIDIA CUDA GPU。

这是**限定 L2 结果**。只读推理对照不适用训练状态 L3。早期数值和预检失败仍保留在仓外原件；官方 `demo.py` 的全量验收见 [ARC 证据](eval-url-arc-234026.md)。本结果使用任务局部 core/compat，不能外推仓库默认固定版本。

## 官方 GSM8K 100 条流程

Slurm Step `197388.0` 运行固定版 `eval.sh`，OpenCompass 客户端和运行器均退出 0。服务端处理了 100 个请求，准确率 42.0%，记录零后端回退。该作业提供完整的 100 条流程证据，独立 logits 对照仍限上文两条提示。

[English evidence](eval-url-gsm8k-qwen25-l2-local.en.md)
