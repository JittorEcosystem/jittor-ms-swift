# BNB NF4 quantized export: bounded local CUDA result / BNB NF4 量化导出：本地 CUDA 限定结果

This supplements the [official quantization examples](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize). The complete local Qwen2-0.5B model substitutes for the original Qwen2.5-1.5B model, which was available only as a pointer. The adapted Jittor code is at [the public implementation commit](https://github.com/King-Wood-Shen/jittor/commit/1b215ccc298b7e634a2d3b7e2756b5558fba791f); the tested Swift source is [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

本文补充[官方量化示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize)。本地完整 Qwen2-0.5B 模型替代了仅有指针的原 Qwen2.5-1.5B 模型。适配代码见[公开实现提交](https://github.com/King-Wood-Shen/jittor/commit/1b215ccc298b7e634a2d3b7e2756b5558fba791f)；实测 Swift 源码为 [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。

| Level / 层级 | Audited result / 已核结果 |
|---|---|
| L1 | One NVIDIA RTX 4090 ran the persisted BNB 4-bit NF4 export on CUDA; 168 Linear4bit modules loaded and produced finite logits. / 单卡 CUDA 上持久化导出重载，168 个 Linear4bit 模块加载并产生有限 logits。 |
| L2 | Independent native Torch/BitsAndBytes CUDA reference used the same fixed five-token input. Mean absolute logit error was 0.061785 (limit 0.10), relative L2 0.016716 (limit 0.10), and Top-10 overlap 10 (minimum 8). / 独立原生 Torch/BitsAndBytes CUDA 对照使用相同固定五 token 输入；平均绝对误差 0.061785（阈值 0.10），相对 L2 0.016716（阈值 0.10），Top-10 重合 10（下限 8）。 |
| L3 | Not applicable to export-only workflow; no training or resume state. / 仅导出，无训练与恢复状态，不适用。 |
| L4 | The public Swift `export` path with `--quant_method bnb --quant_bits 4 --bnb_4bit_quant_type nf4 --bnb_4bit_use_double_quant true` produced persisted reloadable U8 NF4 weights and quantization state. Model and output paths were local inputs. / 公开 Swift `export` 路径按上述选项生成可持久化重载的 U8 NF4 权重和量化状态；模型与输出路径为本地输入。 |

The selected export and numerical checks exited successfully. A separate unchanged repository structure check passed 1,409 tests and skipped four (two declared, two because pytest-xdist was absent). An earlier structure attempt failed because its CUDA toolchain path was missing; earlier import and quantization failures are retained outside this repository. The native reference used Torch 2.11, BitsAndBytes 0.50.2 and Triton 3.6; the adapted side used BitsAndBytes 0.43.3 and Triton 2.3. This is a task-local summary, not a portable full runner. The original model, AWQ, GPTQ, FP8, other models, speed and memory performance remain unverified. It does not establish whole-task support.

选定导出与数值对照成功退出。另一次未改断言的仓库结构检查为 1,409 通过、4 跳过（2 项声明跳过，2 项因未安装 pytest-xdist）；先前一次结构检查因缺少 CUDA 工具链路径而失败，早期导入与量化失败原件均在仓外保留。独立原生对照使用 Torch 2.11、BitsAndBytes 0.50.2、Triton 3.6；适配侧使用 BitsAndBytes 0.43.3、Triton 2.3。本页为任务局部摘要，不提供完整可移植运行器。原模型、AWQ、GPTQ、FP8、其他模型及速度和显存性能仍未验证，不构成整项通过。
