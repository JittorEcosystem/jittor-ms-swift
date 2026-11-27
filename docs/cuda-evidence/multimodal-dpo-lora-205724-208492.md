# Multimodal DPO LoRA on CUDA / CUDA 多模态 DPO LoRA

The unchanged [official LoRA script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo/lora.sh) trained Qwen2.5-VL-7B-Instruct in BF16 on `swift/RLAIF-V-Dataset#20000` with two RTX 4090 GPUs and DeepSpeed ZeRO-2. Step `205724.0` on `cscg-qh10` reached step 1210 before the JIT loader reported that it could not apply additional memory protection. Step `208492.0` on `cscg-qh09` resumed the verified step 1200 checkpoint and completed all 1,238 updates with Slurm exit `0:0`.

最终 200 条样本评估损失为 0.80975341796875，偏好准确率约 56%。验收比对了续训前后的 253 条训练历史，最终检查点包含 392 个 LoRA 张量、两个 ZeRO-2 优化器分片、两份 RNG 状态及调度器状态。最终检查点的 16 个文件均通过 SHA-256 校验。 [验收记录](multimodal-dpo-lora-205724-208492/acceptance.json) · [检查点清单](multimodal-dpo-lora-205724-208492/SHA256SUMS)

## Reproduction / 复现配置

- Use the [Swift source patch](realworldqa-vllm-piecewise-200504/swift.patch) for `4dabd90cc9d2409e562c656a2cffb93729e1c0de` and the [video training runtime base](videochatgpt-sft-200387-200715.md) for `b9fcf16cd0c0d2b6d429025040ce17933b426956`. Apply the [CUDA swap patch](multimodal-dpo-lora-205724-208492/jittor-swap.patch) to obtain the tested runtime. The two-rank worker enters the pinned Swift `rlhf.py` entrypoint after verifying Jittor CUDA ownership and activating the pinned DeepSpeed adapter.
- 使用 DeepSpeed `f5af15c2b4da10411e340850c00ba0cb5b14fd87`、CUDA 12.2、节点本地临时目录，并设置 `JT_SAVE_MEM=1`、`device_mem_limit=19327352832`、`cpu_mem_limit=38654705664`、`async_execution=0` 和 `auto_flush_ops=0`。续训使用 [Transformers 4.56.2 补丁](videochatgpt-sft-200387-200715/transformers-resume.patch)并由启动器追加 `--resume_from_checkpoint`。
- This verifies the specified two-GPU LoRA workflow. Independent end-to-end numerical parity was unmeasured. The separate official `full.sh` uses four GPUs and ZeRO-3 and requires its own acceptance.
