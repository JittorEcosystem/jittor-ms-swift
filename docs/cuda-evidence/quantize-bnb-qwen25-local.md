# BNB NF4 quantized export: original Qwen2.5 recipe / BNB NF4 量化导出：原 Qwen2.5 配方

This bounded result covers the fixed [official `bnb.sh` example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bnb.sh) with Qwen2.5-1.5B-Instruct and a complete local copy of its public weights. The tested Swift source is [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); the adapted Jittor implementation is [1b215ccc](https://github.com/King-Wood-Shen/jittor/commit/1b215ccc298b7e634a2d3b7e2756b5558fba791f). The local model path required explicit `--model_type qwen2 --template qwen2_5` to select the same registry identity and template. The literal shell file was therefore not run unchanged.

本限定结果覆盖固定版本[官方 `bnb.sh` 示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bnb.sh)的 Qwen2.5-1.5B-Instruct 配方，使用该公开模型权重的完整本地副本。实测 Swift 源码为 [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，Jittor 适配实现为 [1b215ccc](https://github.com/King-Wood-Shen/jittor/commit/1b215ccc298b7e634a2d3b7e2756b5558fba791f)。本地模型路径须明确指定 `--model_type qwen2 --template qwen2_5`，以选择同一注册身份与模板，因此没有逐字执行原 shell 文件。

| Level / 层级 | Audited result / 已核结果 |
|---|---|
| L1 | One NVIDIA RTX 4090 loaded persisted native and adapted BNB NF4 artifacts on CUDA; 196 Linear4bit layers produced finite logits without fallback. / 单卡 CUDA 重载原生与适配侧持久化 BNB NF4 产物；196 个 Linear4bit 层产生有限 logits，未检测到回退。 |
| L2 | Independent native Torch/BitsAndBytes CUDA used the same fixed five-token input. Mean absolute logit error was 0.027776 (limit 0.10), relative L2 was 0.011126 (limit 0.10), and Top-10 overlap was 10 (minimum 8). / 独立原生 Torch/BitsAndBytes CUDA 使用同一固定五 token 输入；平均绝对误差 0.027776（阈值 0.10）、相对 L2 0.011126（阈值 0.10）、Top-10 重合 10（下限 8）。 |
| L3 | Not applicable to export-only workflow. / 仅导出，无训练与恢复状态，不适用。 |
| L4 | Public Swift `export` retained the original `--quant_method bnb --quant_bits 4 --bnb_4bit_quant_type nf4 --bnb_4bit_use_double_quant true` settings and produced reloadable U8 NF4 weights with quantization state. / 公开 Swift `export` 保留原量化参数，生成可重载的 U8 NF4 权重及量化状态。 |

The selected export and comparison exited successfully. Earlier attempts failed at task-local path, model type and template selection; those failures remain in the private raw record. Native reference versions were Torch 2.11 and BitsAndBytes 0.50.2; the adapted side used BitsAndBytes 0.43.3. The original linked directory has 18 scripts. This result covers only `bnb.sh`; the other 17 scripts, other models, speed and peak memory are unverified. It does not establish whole-row support. The full machine-specific runner and raw logs remain outside this repository.

选定导出与对照成功退出。先前尝试分别在任务局部路径、模型类型和模板选择处失败，原件仍在仓外保存。独立原生对照使用 Torch 2.11、BitsAndBytes 0.50.2；适配侧使用 BitsAndBytes 0.43.3。支持表所链接目录共有 18 个脚本，本结果只覆盖 `bnb.sh`；其余 17 个脚本、其他模型、速度和峰值显存仍未验证，不构成整行通过。完整机器专用运行器与原始日志留在仓外。
