# Qwen2.5-VL GPTQ quantization on CUDA / Qwen2.5-VL GPTQ CUDA 量化

Both runtimes executed the fixed Swift script with the original Qwen2.5-VL-3B-Instruct model on one RTX 4090. Both used Transformers 4.56.2, GPTQModel 2.2.0, Optimum 1.26.1 and Decord for video decoding. The calibration used 256 samples from Chinese and English Alpaca, COCO and VideoChatGPT, with a batch size of one, a 2,048-token limit and the original 12-frame video limit. [Official script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/gptq.sh) · [Jittor implementation](https://github.com/King-Wood-Shen/jittor/commit/0c44ee21947ce33888ca91da31d2e067d2145adc)

两端均在单张 RTX 4090 上执行固定版本脚本，使用原 Qwen2.5-VL-3B-Instruct 模型、Transformers 4.56.2、GPTQModel 2.2.0 和 Optimum 1.26.1，视频采用 Decord。校准保留中英 Alpaca、COCO 和 VideoChatGPT 四个数据源，共 256 条样本，批量为 1，序列上限为 2,048，视频上限为 12 帧。

The small CUDA GPTQ probe matched quantized weights, scales, zero points, group indices and layer outputs exactly. Both persisted exports contained 252 sets of 4-bit packed weights, zeros, scales and group indices. The same 112×112 RGB image produced matching token IDs and grids and 151,936 finite logits. Jittor recorded MAE 0.01072, relative L2 0.00473, equal Top-1 and 10/10 Top-10 overlap without backend fallback.

CUDA 小层对拍的量化权重、scale、zero point、分组索引和层输出逐值一致。两端持久化产物均包含 252 组 4-bit 权重、zero point、scale 和分组索引。同一张 112×112 RGB 图像获得一致的输入 token 和图像网格，均输出 151,936 个有限 logits。Jittor 的 MAE 为 0.01072，相对 L2 为 0.00473，Top-1 一致、Top-10 重合 10/10，后端回退为 0。

PyTorch step `203698.0` recorded a 10.90 GiB export and 3.37 GiB reload peak in reserved CUDA memory. It retained the allocation after both reloads and was canceled at the walltime limit. Jittor step `203890.0` exited successfully with 14.38 GiB and 3.37 GiB peak reserved for export and reload, respectively.

PyTorch Step `203698.0` 的导出与重载显存预留峰值分别为 10.90 和 3.37 GiB。两次重载均已保存结果，等待 Jittor 复用租约时达到时限。Jittor Step `203890.0` 正常退出，导出与重载显存预留峰值分别为 14.38 和 3.37 GiB。

[Acceptance receipt / 验收记录](quantize-gptq-qwen25vl/acceptance.json)
