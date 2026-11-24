# VideoChatGPT LoRA on two CUDA GPUs / 双卡 CUDA 视频理解微调

The unchanged [official Swift video example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh) trained Qwen2.5-VL-7B-Instruct on `swift/VideoChatGPT:all` in BF16 with LoRA and DeepSpeed ZeRO-2. The resumed Step `200715.0` ran on two RTX 4090 GPUs on `cscg-qh07` and exited `0:0`. It completed all 199 optimizer steps over one epoch and recorded final evaluation loss `1.2122576236724854`.

原脚本使用 Qwen2.5-VL-7B-Instruct、`swift/VideoChatGPT:all`、BF16 LoRA 及双卡 DeepSpeed ZeRO-2。作业 `200387.0` 提供了第 50、100、150 步检查点。续训 `200715.0` 从第 150 步恢复，验收程序核对了这三个检查点的历史，并验证第 199 步的 392 个 LoRA 张量、两张卡的 ZeRO-2 优化器和 RNG 状态，以及调度器状态。归档的 48 个文件均通过 SHA-256 校验。

Earlier resume Step `200555.0` reached 198 of 199 updates. The Trainer patch restores the last partial gradient accumulation group. Step `200637.0` reached the 199th update and failed with a shared filesystem quota error during final evaluation and save. Step `200715.0` writes receipts and checkpoints to node-local storage and verifies the archive on the login node before releasing the allocation. The evidence covers this exact two-GPU configuration and its selected software revisions. Independent parameter-level numerical parity remains unmeasured.

## Reproduction / 复现配置

- Use the [Swift 4.5.2 source patch](realworldqa-vllm-piecewise-200504/swift.patch) for revision `4dabd90cc9d2409e562c656a2cffb93729e1c0de` and the [Jittor source patch](videochatgpt-sft-200387-200715/jittor.patch) on base `507742d6c03fcad9a8609d078811dc5c4f7eea00`. The tested Jittor source was `b9fcf16cd0c0d2b6d429025040ce17933b426956`.
- Use DeepSpeed source `f5af15c2b4da10411e340850c00ba0cb5b14fd87` (wheel `0.19.7+f5af15c2`, compiled extensions disabled), `DS_ACCELERATOR=cuda`, Triton 3.6.0 via the Jittor bridge, and TensorBoardX 2.6.4. The CUDA toolkit was 12.2 and both GPUs were RTX 4090.
- Keep the fixed upstream script SHA-256 `9430042be0ae4bd0a3df58556f04028eab975bd7035d6d9564c438052841dc8c`. The official video archive SHA-256 was `0b0e607fa0e617b2050736ae3bd666dae512eb269cff851359570cc42036f334`.
- Set `JT_VIDEO_JITTOR_PYTHON` and `JT_VIDEO_ORACLE_PYTHON` to the candidate and native Python executables. Prepend the [bridge directory](videochatgpt-sft-200387-200715/bridge) to `PATH` and set `JT_SWIFT_LAUNCHER` to its `launch-python`. The native interpreter starts torchrun with CUDA masked. The workers restore the original GPU visibility, enable the Jittor Torch frontend and arm the DeepSpeed adapter before entering Swift.
- Set `JITTOR_TORCH_SHIM=1`, `JITTOR_TORCH_ALLOW_STUB=0`, `JT_USE_CUDA=1` and `JITTOR_TORCH_DISTRIBUTED_AUTO_INIT=1`. Select distinct loopback ports for `MASTER_PORT` and `JITTOR_TORCH_DISTRIBUTED_STORE_PORT` and set `JITTOR_DIST_RENDEZVOUS_DIR` to an allocation-local directory. The latter port serves the Jittor NCCL rendezvous alongside torchrun.
- 两轮均使用原模型 Qwen/Qwen2.5-VL-7B-Instruct、原数据 `swift/VideoChatGPT:all`、BF16 LoRA、双卡 DeepSpeed ZeRO-2 及原 1 epoch 计划。不可序列化的 DataLoader 配置在消费采样器前切回顺序取数据，保留样本顺序。续训只在启动层追加 `--resume_from_checkpoint`，保持原训练和评估参数。
- Apply the [Transformers 4.56.2 Trainer patch](videochatgpt-sft-200387-200715/transformers-resume.patch) for the resumed segment. After skipping previously consumed batches, it computes gradient accumulation groups and the final synchronization point from the remaining batches. Epoch progress still uses the full epoch length.
- 在节点本地 `/tmp` 写入日志和终点检查点。退出前复制并校验原始产物，保留两张卡的随机数状态和 ZeRO-2 优化器状态。用 [产物验收脚本](videochatgpt-sft-200387-200715/verify_video_artifacts.py) 核对第 50、100、150 步的历史与第 199 步产物。

| Artifact / 产物 | SHA-256 |
|---|---|
| Final adapter / 最终适配器 | `912d839fef4ec0b433b5f19f162505b3daf6286a68d87fcd7641dca0e08ee63e` |
| Final trainer state / 最终训练器状态 | `ec79ee1001168dc6e3b938ec614ca0aa094ed904e85b10c1e58db6ca6ce75d65` |
| Raw archive manifest / 原始归档清单 | `8b0b0e99f331bb18fd612a95db28d4c740c49067836c0cb6faf8f9a1902597b4` |
| Resume checkpoint verification / 续训检查点校验 | `b797d36bcb84d04fde362674256e4b52807437d5c34f4b4f07a7f11b3456ad20` |
