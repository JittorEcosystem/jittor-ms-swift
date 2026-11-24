# COCO image caption LoRA on CUDA / 单卡 CUDA 图像描述微调

The unchanged [official Swift caption example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh) trained Qwen2.5-VL-7B-Instruct with BF16 LoRA and the original COCO 2014 caption dataset. Step `200716.0` resumed optimizer step 100 from `200507.0` and finished all 1,245 optimizer steps on one RTX 4090 on `cscg-qh10` with exit `0:0`. The final evaluation loss was `1.4506843090057373`.

官方脚本在单卡上完成一轮训练和最终评估。验收核对了源检查点的 10 个文件和续训前后的训练历史，以及最终检查点中的 392 个 LoRA 张量、优化器、调度器和 RNG 状态。归档的 52 个文件均通过 SHA-256 校验。 [验收结果](coco-caption-sft-200507-200716/acceptance.json)

Step `200507.0` advanced to optimizer step 172 before a shared filesystem quota error. The accepted continuation used the verified step 100 checkpoint and wrote logs and outputs to allocation-local storage. The result verifies the original workflow on the recorded runtime and device. Independent parameter-level numerical parity remains unmeasured.

## Reproduction / 复现配置

- Use Python 3.11, CUDA 12.2, TensorBoardX 2.6.4 and the [Swift 4.5.2 patch](realworldqa-vllm-piecewise-200504/swift.patch) for `4dabd90cc9d2409e562c656a2cffb93729e1c0de`. Apply the [COCO loader integration patch](coco-caption-sft-200507-200716/caption-swift.patch) to reproduce Swift commit `fe53f8a2b03f8507533dff1a57ec619ac2283e5b`. Set `SWIFT_COCO2014_CAPTION_BUILDER` to the local path of the [reviewed ModelScope builder](coco-caption-sft-200507-200716/coco_2014_caption.py). It uses the dataset's original CSV archives.
- Use the [Jittor core patch](latex-ocr-sft-200466-200714/jittor.patch) on `10ba0dd82402efde6910b128b7f6131e873bf50f`. The tested candidate was `50aeb8624a18d48a659603ea9cf16c9243ee02fa`. Use its Torch frontend with `JITTOR_TORCH_SHIM=1`, `JITTOR_TORCH_ALLOW_STUB=0`, `JT_USE_CUDA=1`, `JT_SAVE_MEM=1`, `device_mem_limit=19327352832`, `cpu_mem_limit=51539607552`, `async_execution=0` and `auto_flush_ops=0`.
- Stage the original Qwen/Qwen2.5-VL-7B-Instruct model in the node-local working directory and run the pinned `examples/train/multimodal/caption.sh` with SHA-256 `b7d7e4543490e0112bca068b82378691e6d2fbe16a021faa53c8132eb6cbb109`. The official data argument is `modelscope/coco_2014_caption:validation#20000`.
- 续训使用[同一个 Transformers 4.56.2 补丁](latex-ocr-sft-200466-200714/transformers-resume.patch)，校验源检查点的完整文件，再由启动器追加 `--resume_from_checkpoint`。用[运行契约](coco-caption-sft-200507-200716/contract.json)和[单卡校验器](latex-ocr-sft-200466-200714/verify_single_sft.py)验收最终产物。

| Artifact / 产物 | SHA-256 |
|---|---|
| Final adapter / 最终适配器 | `20e7bead6248fcdc70032993d9247eb819f14a96133da736de0068f7266260c8` |
| Final trainer state / 最终训练器状态 | `dcb207a519709e49463ee205276f72782be9911266e57de7728520886c569812` |
| Raw archive manifest / 原始归档清单 | `917d1f3b3d150ec64b4b361e04119777a44776d9fb6182623e7142ae5ec71a28` |
| Resume checkpoint verification / 续训检查点校验 | `2c7be0f8d687dcee603270a6a8b9748157c2138dad73a8ee7045f986d3af5b3e` |
