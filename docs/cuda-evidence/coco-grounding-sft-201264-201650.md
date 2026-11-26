# COCO visual grounding LoRA on CUDA / 单卡 CUDA 视觉定位微调

The unchanged [official Swift grounding script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh) used Qwen2-VL-7B-Instruct with BF16 LoRA and the original `AI-ModelScope/coco#20000` dataset. Step `201650.0` resumed optimizer step 100 from `201264.0` and completed all 1,238 optimizer steps on one RTX 4090 on `cscg-qh10`. Slurm recorded `COMPLETED` with exit `0:0`. The final evaluation covered 200 examples, with loss `0.6484522819519043` and token accuracy `0.7348277269282342`. [Acceptance record](coco-grounding-sft-201264-201650/acceptance.json)

官方脚本完成一轮训练及最终评估。验收比对了第 100 步检查点的 10 个文件和续训前后的训练历史，并检查了最终检查点的 392 个 LoRA 张量、优化器、调度器及 RNG 状态。原始归档的 50 个文件均通过 SHA-256 校验。独立原生后端的全轮次参数级数值对照未测。 [归档校验清单](coco-grounding-sft-201264-201650/SHA256SUMS)

## Runtime and reproduction / 运行与复现

- Earlier single-GPU runs first hit device OOM during shared storage migration (`200718.0`, `200768.0`), then Slurm host OOM during the first evaluation (`200962.0`). The captured runtime accounts for alias-group allocations against the device budget and limits optional host swap allocations, with spill files on node-local storage. CPU and CUDA preflight checks exercised native checkpoint recomputation and gradient parity, and mixed boolean indexing assignment.
- 在 Jittor `10ba0dd82402efde6910b128b7f6131e873bf50f` 上应用[运行时补丁](coco-grounding-sft-201264-201650/jittor.patch)，实测提交为 `7618a88e060654c9f3a2797185749eb6a3015e90`。运行环境使用 Python 3.11、CUDA 12.2、TensorBoardX 2.6.4 和 [Swift 补丁](realworldqa-vllm-piecewise-200504/swift.patch)对应的 `4dabd90cc9d2409e562c656a2cffb93729e1c0de`。
- Set `JITTOR_TORCH_SHIM=1`, `JITTOR_TORCH_ALLOW_STUB=0`, `backend_fallback=error`, `JT_USE_CUDA=1`, `JT_SAVE_MEM=1`, `device_mem_limit=19327352832`, `cpu_mem_limit=38654705664`, `async_execution=0` and `auto_flush_ops=0`. The allocation had a 120 GiB host memory limit. Model, logs, swap files and checkpoints were staged on node-local storage.
- 第 100 步源检查点使用同一 Jittor 版本和 24 GiB 主机交换上限生成。续训使用 [Transformers 4.56.2 补丁](latex-ocr-sft-200466-200714/transformers-resume.patch)。校验源检查点后，启动器向 `swift sft` 追加 `--resume_from_checkpoint`。使用[运行契约](coco-grounding-sft-201264-201650/contract.json)和[单卡校验器](latex-ocr-sft-200466-200714/verify_single_sft.py)复核最终产物。 [续训检查点校验回执](coco-grounding-sft-201264-201650/resume-proof.txt)

| Artifact / 产物 | SHA-256 |
|---|---|
| Final adapter / 最终适配器 | `193c4b2c85026b88aeacb4fdd3d165c13d1bc37c6f72207577338d36e39a4f88` |
| Final trainer state / 最终训练器状态 | `95120139f9cdff2797157005f28345e2211f35cb768da3eaa95b9de20f24031d` |
| Validation dataset / 评估样本清单 | `11178a013416e1bedb55108dd10ed597cbc41d976ce31b350e0bf367988217df` |
| Raw archive manifest / 原始归档清单 | `60686df933dbcf3f8fb590da53550737ccc84ba13f7bd6b91dd04fcfe92a3c12` |
