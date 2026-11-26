# Qwen3-30B-A3B FP8 export on CUDA / CUDA MoE FP8 导出

## Dual RTX 4090, cuDNN SDPA, expert sync

The pinned Swift script exported the original Qwen3-30B-A3B in Transformers 4.56.2. The device map placed 24 decoder layers on each RTX 4090 in s1. Each device passed the 23,500 MiB free-memory check against a 20.82 GiB estimated export peak. PyTorch Step `206571.0` and Jittor Step `206638.0` exported the same 128×128 FP8 block format with 18,624 weight and scale groups, including 18,432 expert weights. Jittor reserved 15.49 and 14.86 GiB at peak during export. The dual-device microtest alternated CUDA devices and matched all quantized values and scales against PyTorch. [Official script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/fp8.sh) · [Jittor commit](https://github.com/King-Wood-Shen/jittor/commit/670b479873ff9177b9bb3b045d6b196252017ccc)

固定版本的 Swift 脚本使用 Transformers 4.56.2 导出原版 Qwen3-30B-A3B，48 层均分给 s1 的两张 RTX 4090。每张卡的导出峰值估算为 20.82 GiB，启动要求至少 23,500 MiB 空闲显存。PyTorch Step `206571.0` 与 Jittor Step `206638.0` 均导出 128×128 FP8 块，包含 18,624 组权重与缩放值，其中有 18,432 组专家权重。Jittor 导出峰值预留显存分别为 15.49 和 14.86 GiB。双卡微测交替切换设备，量化权重和缩放值与 PyTorch 逐元素一致。

In Step `206698.0`, PyTorch reloaded the Jittor checkpoint and reproduced all 303,872 logits from its own export exactly. Both runtimes then independently loaded that checkpoint with cuDNN SDPA. The Jittor run synchronized each expert and its projections on their CUDA device. Both prompts matched exactly, with no backend fallback. The default reload comparison in `206638.0` exceeded the tolerances.

在 Step `206698.0` 中，PyTorch 重载 Jittor 产物所得 303,872 个 logits 与 PyTorch 自己导出的基准逐元素一致。随后两边独立重载这份产物并使用 cuDNN SDPA。Jittor 在实际 CUDA 设备上同步各专家及其投影，两条提示词的输出全部一致，后端回退次数为零。Step `206638.0` 的默认重载对照误差超出了验收阈值。

The [reproduction files](../../tools/task_quantize_fp8_moe/) provide the `swift` wrapper, the dual-device microtest and the independent reload check. Put the wrapper directory first on `PATH` in the Jittor shim environment. Set `MOE_ALLOCATED_DEVICES` to the step's original `CUDA_VISIBLE_DEVICES` and `FP8_RECEIPTS` to an existing results directory before running the pinned script. The wrapper restores the two-device allocation, uses the Swift exclusion list recorded from the PyTorch model and runs the original Transformers quantizer in the target CUDA device scope. Run `check_fp8_fenced.py ARTIFACT RECEIPTS` on each runtime with `FP8_CUDNN_SDPA=1` and set `FP8_FENCE_EXPERTS=1` for the Jittor run through `strict_run.py`. Each receipt directory must include the export's `device_map.json`. Compare the two receipt directories with `compare_moe.py`.

复现时，在 Jittor shim 环境下将脚本目录放到 `PATH` 首位，执行官方脚本前把 Step 原始的 `CUDA_VISIBLE_DEVICES` 保存到 `MOE_ALLOCATED_DEVICES`，并将 `FP8_RECEIPTS` 指向已有结果目录。包装脚本恢复双卡可见性，复用 PyTorch 按 Swift 规则生成的排除列表，在参数所属设备上执行原版量化函数。重载检查中两边均设 `FP8_CUDNN_SDPA=1`，Jittor 通过 `strict_run.py` 执行并设 `FP8_FENCE_EXPERTS=1`。重载记录目录复制导出的 `device_map.json`，再用 `compare_moe.py` 对比两份结果。

[Acceptance receipt / 验收记录](quantize-fp8-qwen3-moe/acceptance.json)
