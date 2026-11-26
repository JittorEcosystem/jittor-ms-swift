# Qwen3-30B-A3B NF4 export on CUDA / CUDA MoE NF4 导出

The pinned Swift script exported the original Qwen3-30B-A3B on one RTX 4090 using BitsAndBytes 0.50.2 and Transformers 4.56.2. PyTorch ran in `205695.0` with expandable CUDA allocator segments. Jittor exported in `206262.0` with 20.27 GiB peak reserved memory. In `206341.0`, all 112,227 checkpoint entries matched the PyTorch export, including 18,432 expert weights and their NF4 state. PyTorch produced identical logits from either checkpoint. [Official script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/bnb.sh) · [Jittor commit](https://github.com/King-Wood-Shen/jittor/commit/670b479873ff9177b9bb3b045d6b196252017ccc)

固定版本的 Swift 脚本在单张 RTX 4090 上导出原版 Qwen3-30B-A3B，使用 BitsAndBytes 0.50.2 和 Transformers 4.56.2。PyTorch 基准 `205695.0` 启用了可扩展显存段。Jittor 导出 `206262.0` 的峰值预留显存为 20.27 GiB。交叉验证 `206341.0` 中，112,227 个持久化条目全部一致，包含 18,432 个专家权重及其 NF4 状态。PyTorch 重载任一产物所得 logits 完全相同。

In Step `206471.0`, both runtimes independently loaded the same checkpoint with cuDNN SDPA and BitsAndBytes CUDA dequantization followed by linear projections. Jittor synchronized the expert inputs and outputs. The two prompts yielded 303,872 finite logits, MAE 0.07626 and 0.09077, and relative L2 0.01960 and 0.02773. Top 1 and all ten Top 10 entries matched for both prompts. Jittor reload peaked at 19.63 GiB reserved. Default fused Jittor reload exceeded the comparison tolerances.

在 Step `206471.0` 中，两个运行时独立重载同一产物，使用 cuDNN SDPA 和 BitsAndBytes 的 CUDA 解量化加线性投影。Jittor 同步专家子算子的输入与输出。两条提示词共得到 303,872 个有限 logits，MAE 分别为 0.07626 和 0.09077，相对 L2 分别为 0.01960 和 0.02773。两个样例的 Top 1 与 Top 10 均一致。Jittor 重载峰值预留显存为 19.63 GiB。默认融合重载路径的误差超出验收阈值。

[Acceptance receipt / 验收记录](quantize-bnb-qwen3-moe/acceptance.json)
