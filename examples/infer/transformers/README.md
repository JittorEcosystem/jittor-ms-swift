# CUDA FP32 有界推理验收

仅覆盖 Qwen2.5-1.5B-Instruct revision `3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34`、完整权重、FP32、eager attention、单卡、batch=1、greedy 最多 4 token。固定 Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，框架固定见 `support/training-protocol.json`。

`cuda_acceptance.py worker` 必须在 Slurm CUDA 计算节点执行；复用现有协议的后端导入、完整 VCS/RECORD 核验、Swift 源码守卫和 TF32 设置。两侧分别使用独立环境与缓存。完整参数逐项验证 FP32、CUDA 驻留、形状和内容哈希。模型文件也完整计算 SHA256。

公开 `TransformersEngine.infer` 使用 temperature=0、max_tokens=4。固定原始输入另验公开 `model.generate` 和 4 步增量 KV cache，每步对比完整前缀重算 logits，覆盖每层 K/V 与序列长度。原生 Torch 与 Jittor 使用相同输入、完整参数、TF32 关闭；所有 logits/KV 预先固定 `atol=rtol=5e-4`，参数哈希和 token 必须完全一致。

`cuda_acceptance.sh` 是本任务服务器目录专用启动器，提交前须完成资源和首次 JIT 许可。任一入口失败即保留 `result.json`，不能将失败解释为支持。该配置不代表整个官方示例目录、多卡、BF16、其他模型或其他推理后端通过。

固定上游目录没有 README；已审计 `batch_ddp.sh`、`bert.sh`、`lora.sh`、`mllm_device_map.sh`、`prm.sh`、`reward_model.sh`，本验收不声称复现这些脚本的全部配置。

2026-11-03 验收：原生 Torch `150401` 与 Jittor 候选 `150469` 均运行在 RTX 4090 / `cscg-qh04`。338 个完整参数名称、形状及 FP32 内容哈希完全相同，共 1,543,714,304 参数；公开 `TransformersEngine.infer` 均返回 `The product of `、4 token、`finish_reason=length`，temperature=0。`model.generate` 的 4 个 greedy token 两侧一致。28 层 KV 长度为 `[14,15,16,17]`；各侧增量 logits 对完整前缀重算的最大误差分别为 `6.0081482e-5`（Torch）和 `6.1035156e-5`（Jittor）。跨后端 232 组数组在 `atol=rtol=5e-4` 下全部通过：增量 logits 最大绝对差 `4.3511391e-5`，完整前缀 logits `7.9154968e-5`，所有 K/V `5.7697296e-5`。候选 fallback 计数 `0→0`。Python 3.11 主机契约 157 项通过，wheel/sdist 与包边界检查通过。

此验收仅支持上述单一 Qwen2.5-1.5B-Instruct FP32/eager/单卡/4-token 配置；不涵盖 BF16、多卡、其他模型或其他推理后端，也不是全目录支持结论。证据含 150401/150469 完整 JSON、参数摘要、逐层数组和 Slurm 账单，索引见 CUDA-02 本地 `evidence`。
