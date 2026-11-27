# `demo_mllm.py` 双卡 CUDA 验收 / Dual-GPU CUDA validation

[机器可读回执 / Machine-readable receipt](demo-mllm-dual-cuda-208861.json) · [复现入口 / Reproduction](../../tools/task_demo_mllm_dual_cuda/run.sh) · [固定上游示例 / Pinned upstream example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py)

## 验收结果 / Results

原生 PyTorch 步 `207828.0` 与 Jittor 步 `208861.0` 均退出 `0:0`。两者使用同一份 Qwen2.5-Omni-7B BF16 权重、Transformers 4.55.2、FlashAttention 2 和两张 RTX 4090。先前失败的最后 40 条及两种流式写法在 Jittor 同一作业内先通过，再进行完整 1,000 条对照。

Native PyTorch step `207828.0` and Jittor step `208861.0` both exited `0:0`. Both used the same Qwen2.5-Omni-7B BF16 weights, Transformers 4.55.2, FlashAttention 2 and two RTX 4090 GPUs. The last 40 requests and both streaming forms passed before the complete 1,000-request run in the same Jittor job.

| 指标 / Metric | 结果 / Result |
|---|---|
| 1,000 条字符错误率，PyTorch / Jittor / CER | 2.91% / 3.03% |
| 最后 40 条字符错误率，PyTorch / Jittor / Tail CER | 4.96% / 4.96% |
| 两种流式相对 PyTorch 文本编辑率 / Stream edit rates | 0.00% / 0.00% |
| 双卡稠密 FlashAttention 对照最大绝对差 / Maximum dense-attention absolute error | 0.000976562 |

下表按 `cuda:0 / cuda:1` 记录模型层前向输出次数。批量和两种流式的有序请求摘要均一致。

Layer forward output counts are shown as `cuda:0 / cuda:1`. Ordered request digests match for the batch and both streaming forms.

| 阶段 / Phase | PyTorch | Jittor | Jittor 回退 / Fallbacks |
|---|---:|---:|---:|
| 批量 / Batch | 13776 / 3444 | 13824 / 3456 | 0 |
| 结构化音频 / Structured audio | 768 / 192 | 768 / 192 | 0 |
| 占位符与附件 / Placeholder and attachment | 768 / 192 | 768 / 192 | 0 |

## 验证范围和输入 / Scope and inputs

固定上游示例的默认音频路径使用校验过的 AISHELL 验证集 CSV 和 WAV 压缩包。Swift 仍用种子 42 选定 1,000 条请求，最大批量仍为 64。启动器采用双卡模型分层，去掉数据集路由字段，把最后一条助手消息留作评分标签，并以校验过的本地副本读取同一个 `weather.wav`。Transformer 的任务局部副本对音频池化临时结果采用等价的非原地转置。验证覆盖音频输入、文本输出和已记录的运行时配置。

The pinned default audio path uses the verified AISHELL validation CSV and WAV archive. Swift still selects 1,000 requests with seed 42 and uses a maximum batch size of 64. The launcher shards the model across two GPUs, removes dataset routing metadata, holds out the final assistant message as the scoring label and reads the original `weather.wav` from a checksum-verified local copy. The task-local Transformers copy uses an equivalent out-of-place transpose on the temporary audio pooling result. Coverage is limited to audio inputs, text outputs and the recorded runtime.

Jittor 源码固定到 `b5daf8da0e06a63a0617f893727810cc3c357681`，复现入口在临时目录应用所附补丁。完整批量的首次双卡故障出现在最后 40 条。取证在同步模式下保留了掩码字节，修复给跨卡复制流补上目标计算流依赖。流式数值故障通过独立稠密 FlashAttention 对照复现，C++ 兼容层读取实际存储步长后，两卡均通过。原始输入、输出与日志留存仓外，回执记录摘要和数值。

The reproduction entry applies the attached patches to Jittor `b5daf8da0e06a63a0617f893727810cc3c357681` in a temporary directory. The earlier dual-GPU batch failure surfaced in the final 40 requests. Synchronized tracing preserved the mask bytes, and the fix orders cross-device copies after the destination compute stream. Independent dense FlashAttention comparisons reproduced the streaming numerical error and passed on both cards after the C++ compatibility layer began reporting actual storage strides. Raw inputs, outputs and logs are retained outside the repository. The receipt records digests and numerical results.

早期双卡算子回归分别验证了 [CUDA 布尔掩码](../../tools/task_demo_mllm_dual_cuda/mask_gate.py)（`207967.0`）、[BF16 音频池化](../../tools/task_demo_mllm_dual_cuda/pool_gate.py)（`208081.0`）和 [跨卡拼接](../../tools/task_demo_mllm_dual_cuda/concat_gate.py)（`208159.0`）。这些是单独的算子检查，完整任务结果来自 `208861.0`。

Earlier two-GPU operator checks covered [CUDA boolean masking](../../tools/task_demo_mllm_dual_cuda/mask_gate.py) (`207967.0`), [BF16 audio pooling](../../tools/task_demo_mllm_dual_cuda/pool_gate.py) (`208081.0`) and [cross-device concatenation](../../tools/task_demo_mllm_dual_cuda/concat_gate.py) (`208159.0`). The complete workflow receipt is from `208861.0`.

在 CUDA 13.0.88 和两张 RTX 4090 的分配中运行。原生环境使用 PyTorch 2.11.0+cu130 与 FlashAttention 2.8.3。准备固定的 Swift、Jittor 和 FlashAttention 源码及校验过的输入，按入口提示设置本地绝对路径，先运行 `bash run.sh native`，再用独立结果运行 `bash run.sh jittor`。输出目录应位于仓库之外。

Run inside a two-RTX-4090 allocation with CUDA 13.0.88. The native environment uses PyTorch 2.11.0+cu130 and FlashAttention 2.8.3. Prepare the pinned Swift, Jittor and FlashAttention sources and verified inputs, set the absolute paths required by the launcher, then run `bash run.sh native` followed by `bash run.sh jittor` with the independent result. Keep evidence outputs outside the checkout.
