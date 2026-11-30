# Agent 推理 CUDA 验收

固定版本 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 `demo_agent.py` 默认入口在单张 RTX 4090 上通过。测试使用 `TransformersEngine`、原版 Qwen2.5-1.5B-Instruct BF16 权重、`max_batch_size=64`、每轮最多 512 个生成 token 和温度 0。运行器保留 Slurm 的单卡设备映射，使用同一模型的本地快照 `3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34`，并显式指定对应的 `qwen2` 模型类型和 `qwen2_5` 模板。[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py)

## infer

Jittor 在 `214893.batch` 完成非流式推理。模型输出 `get_current_weather(location="Beijing")`，接收示例的工具结果，并生成含晴天、32 度和 50% 湿度的答复。PyTorch `214666.batch` 完成同样的功能断言。

## infer_stream

同一个 Jittor Step 完成流式工具调用、工具结果回填和最终答复。两种模式共生成两次结构化调用，运行中 CUDA fallback 为 0。Slurm 记录为 `COMPLETED 0:0`。

## 数值对照

独立 PyTorch 2.11.0+cu130 对照来自 `214669.batch`。两端使用完全相同的 211 个输入 token，完整 logits 形状为 `[1, 211, 151936]`。最大逐 token 相对 L2 为 **0.015871**，上限为 0.10。中位数为 0，最高分 token 在 211 个位置全部一致，平均 NLL 相对增加 0.036%。

Jittor 修复对齐了 FlashAttention 的编译标志和 BF16 RMSNorm 的 FP32 归约顺序。首层残差输入的归一化结果从 13 个元素有差异降到 0。开启隐藏状态收集的附加回放与默认前向 logits 不完全一致，因此数值验收只采用默认前向保存的 logits。[Jittor 修复提交](https://github.com/King-Wood-Shen/jittor/commit/8454726551345e04b6bab7c8dd6e7132636cc158) · [PyTorch CUDA mean 源码](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/ReduceMomentKernel.cu) · [PyTorch FlashAttention 构建配置](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/CMakeLists.txt)

证据覆盖该脚本的默认 TransformersEngine 路径。vLLM、LMDeploy、注释中的续写函数和性能均未纳入此次验证。[验收数据](agent-demo-bf16-parity.json) · [历史功能及数值记录](agent-demo-official-default-bf16.md) · [早期 FP32 记录](agent-demo-qwen25-local.md)
