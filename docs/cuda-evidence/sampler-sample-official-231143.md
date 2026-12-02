# 官方模型生成数据采样 CUDA 对照

Swift 固定提交为 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。原 `examples/sampler/sample/sample.sh` 使用 Qwen2.5-VL-3B-Instruct、ModelScope competition_math 的 16 道题、每题 4 个候选、2048 输入上限及 768 生成上限。原 Math ORM 和 Qwen2.5-Math-PRM-7B 均参与评分，PRM 阈值保留 0.8。

| 运行时 | RTX 4090 | Slurm Step | 输出 |
| --- | --- | --- | --- |
| PyTorch | 4 张 | `229283.0` | 退出码 0，22 条偏好记录 |
| Jittor | 4 张 | `231143.0` | 退出码 0，16 题、64 个候选、ORM 和 PRM 各 16 次评分，23 条偏好记录 |

两端输出均能解析为 JSONL，保留记录的回复和拒绝回复均非空。Jittor 的覆盖断言检查了每题候选数和两类评分返回的长度，主进程后端 fallback 计数为 0。采样包含随机性，两端使用不同 vLLM 和 Transformers 版本。此验收覆盖采样、评分与写出，不建立逐条回复或评分的数值等价性。

两端 vLLM 使用 0.72 显存占比、2816 总上下文和 16 并发序列，并跳过纯文本数据用不到的合成视觉启动探测。Jittor 采用 eager 执行和 Triton attention，将 PRM 固定到官方评分组的首张卡，复用 [采样兼容代码](../../tools/task_sampler_cuda)。这些运行时设置适用于记录的 CUDA 配置。

[英文证据](sampler-sample-official-231143.en.md) · [早期小模型实验](sampler-sample-qwen2-local.md)
