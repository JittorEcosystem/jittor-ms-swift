# Qwen2.5 self-cognition on the default CUDA installation / 自我认知默认安装 CUDA 验收

All four official entrypoints passed for Qwen2.5-3B-Instruct in BF16 on one NVIDIA GeForce RTX 4090. The tested integration snapshot `4f0cfc4833481de8efbf6b96e23f7d65f0cc476c` installs Jittor and jittor-compat from `4b92e2e735942dc234b80c2c058a1092a4bfe7fb`. The Swift pin is `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. Installed module paths, all four official source files and all 13 base-model files were verified. The CUDA probe recorded the fallback policy as `error`. [Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition) · [Jittor fix](https://github.com/King-Wood-Shen/jittor/commit/4b92e2e735942dc234b80c2c058a1092a4bfe7fb)

四个官方入口均在单张 RTX 4090 上通过。模型为 Qwen2.5-3B-Instruct BF16。实测集成快照的 Jittor 和 jittor-compat 固定版本均为 `4b92e2e735942dc234b80c2c058a1092a4bfe7fb`，Swift 固定为 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。已核对实际安装路径、四份原始入口源码和 13 份基础模型文件。CUDA 探针记录的 fallback 策略为 `error`。

| Official entrypoint / 官方入口 | Result / 结果 |
| --- | --- |
| `sft.sh` | 94 steps, 19 finite positive gradient norms, 252 finite nonzero LoRA B tensors, final loss 1.22843309 / 94 步，19 次有限非零梯度范数，252 个有限非零 LoRA B 张量，最终 loss 1.22843309 |
| `infer.sh` | Reloaded the CLI checkpoint and identified Xiao Huang and ModelScope in the original prompts / 重载 CLI checkpoint，原始问答确认“小黄”和“魔搭” |
| `self-cognition-sft.ipynb` | All seven code cells completed, 94 steps, 19 finite positive gradient norms, 252 finite nonzero LoRA B tensors, final loss 1.22057709 / 7 个代码单元完成，94 步，19 次有限非零梯度范数，252 个有限非零 LoRA B 张量，最终 loss 1.22057709 |
| `infer.ipynb` | All four code cells completed. The Notebook checkpoint answered the three original prompts, including identity, trainer and sleep advice / 4 个代码单元完成，Notebook checkpoint 回答三个原始问题，包括身份、训练方和睡眠建议 |

The previous default pin `507742d6` produced gradient norms of zero at steps 1, 5 and 10 in Slurm step `200404.0`. That baseline was stopped after reproducing the issue. The backport isolates gradient mode per thread. The first CLI step on the backport recorded a gradient norm of 4.52297258.

旧默认版本 `507742d6` 在 Slurm 步骤 `200404.0` 的第 1、5、10 步均记录到零梯度，复现后提前结束。回移修复使梯度模式按线程隔离。修复版 CLI 首步梯度范数为 4.52297258。

The four entrypoints ran sequentially in Slurm step `200423.0`. The enclosing step recorded `1:0` because a post-run text checker escaped the whitespace pattern twice and rejected a correct reply. The runner used `set -Eeuo pipefail` and reached that checker after all four invocations completed. A corrected audit read the original GPU logs, checked the actual replies and verified both saved adapters. The original step status is retained.

四个入口在 Slurm 步骤 `200423.0` 串行执行。外层步骤退出 `1:0`，原因是四个入口完成后，文本检查器对空白模式重复转义，误拒正确回答。执行器启用了 `set -Eeuo pipefail`，四个入口完成后才到达该检查。修正后的审计重新核对了原始 GPU 日志、实际回答和两套 adapter，原退出码照实保留。

| Artifact / 产物 | SHA-256 |
| --- | --- |
| CLI adapter at checkpoint 94 / CLI 最终 adapter | `9c14339cbfd8a4015cc40429976c4f75ed47896dea2f4a34e6724f68b17200fd` |
| Notebook adapter at checkpoint 94 / Notebook 最终 adapter | `b99d8c856cc76d19a64c26acaa0c02a9fbc99d1d040aca90796004f731032275` |
| Corrected four-case audit / 四用例复核回执 | `5ebc003e25ca7f64100dcc683b0516c29d12b21da3c6971ccaa51771740360a4` |

This result covers the official workflow, LoRA updates and representative inference under the recorded installation. The independent native PyTorch CUDA runs are documented in the earlier candidate record. Parameter-level L2 parity and performance remain unmeasured.

本次验证覆盖登记版本下的官方流程、LoRA 更新和代表性推理。原生 PyTorch CUDA 对照见先前候选版记录。参数级 L2 与性能未测。[Earlier candidate record / 先前候选版记录](self-cognition-qwen25-candidate-cuda.md)
