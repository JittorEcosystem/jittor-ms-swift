# AISHELL-1 LoRA on a single CUDA GPU / 单卡 CUDA 音频模型微调

The unchanged [official Swift audio example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh) trained Qwen2-Audio-7B-Instruct in BF16 on the original AISHELL-1 validation data. Step `200735.0` resumed at optimizer step 400 from `200465.0` and completed all 1,241 optimizer steps on one RTX 4090 on `cscg-qh13` with exit `0:0`. Final loss over 143 evaluation rows was `0.04692855477333069`.

单卡跑完原脚本指定的一轮训练。验收比对第 400 步检查点的 10 个文件及续训日志历史，检查了最终产物中的 448 个 LoRA 张量、优化器、调度器及 RNG 状态。归档的 50 个文件逐一通过 SHA-256 校验。 [验收结果](aishell-audio-sft-200465-200735/acceptance.json)

Earlier retries stopped during dependency import or AISHELL-1 split discovery. The accepted run used Transformers 4.48.3 from the original version constraint. When the SDK could not discover the split, the loader verified the roster of 14,326 audio paths against the official archive. Swift retained the original data arguments and preprocessing and reproduced the first run's counts of 19,857 train rows and 143 evaluation rows. Independent parameter-level numerical parity remains unmeasured.

## Reproduction / 复现配置

- Use the [Swift 4.5.2 patch](realworldqa-vllm-piecewise-200504/swift.patch) for `4dabd90cc9d2409e562c656a2cffb93729e1c0de` and the [Jittor core patch](latex-ocr-sft-200466-200714/jittor.patch) on public base `10ba0dd82402efde6910b128b7f6131e873bf50f`. Audio used core `50aeb8624a18d48a659603ea9cf16c9243ee02fa`.
- Apply the [adapter-only patch](aishell-audio-sft-200465-200735/audio-adapters.patch) to the `adapters` subtree at `088593618715165c13c79db6b796e786a35a27e2` and install that package separately. The adapter source was `ecb2f1c37381f2f31e858720ef76cc2f964f9fe0`. Use CUDA 12.2, Python 3.11, TensorBoardX 2.6.4 and librosa 0.11.0.
- Preserve the original `pip install "transformers==4.48.*"` in `audio.sh`. Run the [trainer hook](aishell-audio-sft-200465-200735/audio-trainer-hook.sh) with a node-local `PIP_TARGET` on `PYTHONPATH`. After the original install, the hook verifies and patches `transformers/trainer.py` from 4.48.3. Keep the seed and training arguments. The resume wrapper supplies `--resume_from_checkpoint` and the optional dataset loader.
- Stage the original AISHELL-1 [ModelScope revision](https://modelscope.cn/datasets/speech_asr/speech_asr_aishell1_trainsets) `b4d5e77b7d53ba3b21c727f04daa5cc2d114de7b` validation CSV and ZIP. SHA-256 values are `8ffada3891f783e2228031a14aaf2c6a14c09f766bb024ec52ddcad80dcf1130` and `800d1415f776e859724239fb099bc8a48f25fab6f634edadadf4fcfc1a4c20a7`. Extract the ZIP alongside the CSV and set `LUNA_AISHELL_VALIDATION` to this directory. The [external plugin](aishell-audio-sft-200465-200735/aishell_validation_plugin.py) uses the staged files only on the SDK's exact missing-validation-split error. Swift still runs its original preprocessing and `validation#20000` sampling.
- 用单张 RTX 4090，设置 `JITTOR_TORCH_SHIM=1`、`JITTOR_TORCH_ALLOW_STUB=0`、`JT_USE_CUDA=1`、`JT_SAVE_MEM=1`、`device_mem_limit=21474836480`、`cpu_mem_limit=51539607552`、`async_execution=0` 和 `auto_flush_ops=0`。把模型 Qwen/Qwen2-Audio-7B-Instruct、数据和训练产物放在节点本地工作目录。原脚本 SHA-256 为 `79842ec6baeb45cb716349f80386873b6c3b34705d08969a61733b0677bd4395`。
- 用[运行契约](aishell-audio-sft-200465-200735/contract.json)和[单卡校验器](latex-ocr-sft-200466-200714/verify_single_sft.py)验收最终检查点。

| Artifact / 产物 | SHA-256 |
|---|---|
| Final adapter / 最终适配器 | `f50665a50d29c238e4ca587295f61ac37926b32f84d1447e52b2ed9feb3634af` |
| Final trainer state / 最终训练器状态 | `2fe05e8139e91641a9faba7cb41295001a19a185f35c4888d3b9b05b6d799444` |
| Raw archive manifest / 原始归档清单 | `08e400cf1b413fb55781181334965d0ea352e12f7b575728ea51672a9607c479` |
