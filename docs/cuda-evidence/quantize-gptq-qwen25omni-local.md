# Qwen2.5-Omni-7B GPTQ export on CUDA / CUDA Omni GPTQ 导出

## Dual RTX 4090 export, Decord, single-GPU reload

The pinned Swift script exported the original Qwen2.5-Omni-7B using Transformers 4.56.2, Optimum 1.26.1 and GPTQModel 2.2.0. Both runs used the four official datasets, 256 samples, batch size 1 and a 2,048-token limit. Both used Decord with the original media limits. Two RTX 4090s hosted the Thinker for calibration and quantization. The Talker and Token2Wav weights stayed in host memory during export, then loaded on CUDA for the single-GPU check. [Official script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/omni/gptq.sh) · [Jittor commit](https://github.com/King-Wood-Shen/jittor/commit/670b479873ff9177b9bb3b045d6b196252017ccc)

固定版本的 Swift 脚本用 Transformers 4.56.2、Optimum 1.26.1 和 GPTQModel 2.2.0 导出原版 Qwen2.5-Omni-7B。两端均使用官方四组数据、256 条样本、批大小 1 和 2,048 token 上限，并以 Decord 按原参数读取媒体。Thinker 在两张 RTX 4090 上完成校准和量化，Talker 与 Token2Wav 在导出期间留在主存，单卡重载时一同加载到 CUDA。

PyTorch exported in `206752.0` and passed image and audio reload in `206790.0`. Jittor completed all 28 layers across `207317.0` and `207329.0`, with peak reserved memory of 20.69 and 20.09 GiB. It resumed from its layer checkpoints and serialized 196 4-bit projection groups in `207348.0`. The CUDA QR factorization for wide projections avoids explicitly forming the inverse Gram product and preserves the GPTQ inverse factor.

PyTorch 在 `206752.0` 导出，在 `206790.0` 通过图像和音频重载。Jittor 在 `207317.0` 和 `207329.0` 完成全部 28 层，双卡峰值预留显存分别为 20.69 和 20.09 GiB，并在 `207348.0` 从检查点恢复、保存 196 组 4-bit 投影。宽投影使用 CUDA QR 构造等价的 GPTQ 逆因子，避免显式构造逆矩阵乘积。

PyTorch independently reloaded the Jittor checkpoint in `207349.0` and matched the native export within tolerance. Jittor independently reloaded it in `207350.0` with no backend fallback. For the image and audio prompts, 304,128 logits were finite. MAE was 0.00916 and 0.00929, relative L2 was 0.00512 and 0.00515, and Top 1 matched both prompts. Top 10 overlap was 10 and 9. Single-card Jittor reload peaked at 11.34 GiB reserved. The audio position index uses CPU metadata inputs before handing indices back to CUDA. Audio pooling uses the explicit two-axis transpose.

PyTorch 在 `207349.0` 独立重载 Jittor 产物，与原生导出的结果在验收误差内一致。Jittor 在 `207350.0` 独立重载同一产物，后端回退次数为零。图像和音频共得到 304,128 个有限 logits，MAE 分别为 0.00916 和 0.00929，相对 L2 分别为 0.00512 和 0.00515。两条提示词的 Top 1 均一致，Top 10 重合数为 10 和 9。Jittor 单卡重载峰值预留显存为 11.34 GiB。音频位置索引统一使用 CPU 元数据，再移回 CUDA。音频池化后使用显式的两轴转置。

The [reproduction files](../../tools/task_quantize_omni_gptq/) contain the `swift` wrapper and the scoped compatibility scripts. Apply `wire_gptq_checkpoint.py` to a private copy of Optimum's GPTQ quantizer, then apply `wire_gptq_cholesky.py` and `wire_gptq_qr.py` in that order to the GPTQModel quantizer. Apply the two Transformers scripts to its model-save and Omni modeling files. Put the private dependency copies and the Jittor shim on `PYTHONPATH`. Set `OMNI_ALLOCATED_DEVICES`, `OMNI_RECEIPTS`, `OMNI_GPTQ_LAYER_CACHE` and `FORCE_QWENVL_VIDEO_READER=decord` before running the pinned export. `OMNI_CALIBRATION_CACHE` optionally enables verified reuse of identical encoded inputs. Use `OMNI_ROPE_INDEX_CPU=1` for the strict Jittor reload and compare its receipts with `compare_logits.py`. The layer and calibration cache directories belong to this model, dependency set and calibration configuration.

复现时，在私有依赖副本中依次应用 Optimum 分层保存脚本、GPTQModel 分解脚本和两个 Transformers 兼容脚本，并将这些副本及 Jittor shim 加到 `PYTHONPATH`。启动固定版本的官方脚本前设置 `OMNI_ALLOCATED_DEVICES`、`OMNI_RECEIPTS`、`OMNI_GPTQ_LAYER_CACHE` 和 `FORCE_QWENVL_VIDEO_READER=decord`。可选的 `OMNI_CALIBRATION_CACHE` 按输入指纹复用一致的编码结果。严格模式重载设 `OMNI_ROPE_INDEX_CPU=1`，然后用 `compare_logits.py` 比较两端结果。检查点目录固定绑定当前模型、依赖与校准参数。

[Acceptance receipt / 验收记录](quantize-gptq-qwen25omni/acceptance.json)
