# BERT BNB quantized export / BERT BNB 量化导出

This bounded result covers the fixed [official `bert/bnb.sh` example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/bnb.sh) using a public Chinese BERT classifier and its `swift/test_bert` LoRA adapter. Tested Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2). Adapted Jittor implementation: [1b215ccc](https://github.com/King-Wood-Shen/jittor/commit/1b215ccc298b7e634a2d3b7e2756b5558fba791f). The local paths required explicit sequence-classification identity, dummy template and two labels, so the shell file was not executed literally.

本限定结果对应固定版本[官方 `bert/bnb.sh` 示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/bnb.sh)，使用公开中文 BERT 分类模型及其 `swift/test_bert` LoRA adapter。实测 Swift 源码为 [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，Jittor 适配实现为 [1b215ccc](https://github.com/King-Wood-Shen/jittor/commit/1b215ccc298b7e634a2d3b7e2756b5558fba791f)。本地路径须显式指定序列分类身份、dummy 模板及双标签，因此没有逐字执行原 shell 文件。

| Level / 层级 | Audited result / 已核结果 |
|---|---|
| L1 | One NVIDIA GPU loaded persisted native and adapted NF4 artifacts; 73 Linear4bit layers produced finite CUDA scores, with zero detected fallback. / 单卡 CUDA 重载原生与适配侧 NF4 产物；73 个 Linear4bit 层产生有限分数，未检测到回退。 |
| L2 | Independent native Torch/BitsAndBytes CUDA used the same two tokenized Chinese texts and model/adapter. Maximum absolute logit difference: 0.004146 (limit 0.08); relative L2: 0.002840 (limit 0.02); both labels matched. / 独立原生 Torch/BitsAndBytes CUDA 使用相同模型、adapter 及两条分词后的中文文本；logits 最大绝对差 0.004146（阈值 0.08），相对 L2 为 0.002840（阈值 0.02），两条标签一致。 |
| L3 | Not applicable to the export and inference workflow; no training state. / 仅导出与推理，没有训练状态，不适用。 |
| L4 | Public Swift CLI merged the LoRA adapter, exported BNB 4-bit NF4 with `--quant_bits 4 --quant_method bnb`, and inferred on two frozen texts from the persisted artifact. / 公开 Swift CLI 合并 LoRA adapter，以原 `--quant_bits 4 --quant_method bnb` 参数导出 BNB 4-bit NF4，并从持久化产物对两条固定文本推理。 |

The selected run and independent comparison exited successfully. Native Torch was 2.11 with BitsAndBytes 0.50.2; the adapted side used BitsAndBytes 0.43.3. The linked quantization directory contains 18 scripts. Two distinct official scripts now have bounded evidence (`bnb.sh` and `bert/bnb.sh`); the other 16 are unverified. Earlier failures remain in private evidence. This is not whole-row acceptance. Raw logs, job identifiers, machine paths and artifact hashes remain outside this repository.

选定运行与独立对照均成功退出。原生 Torch 为 2.11、BitsAndBytes 0.50.2，适配侧为 BitsAndBytes 0.43.3。支持表链接的量化目录含 18 个脚本；其中 `bnb.sh` 与 `bert/bnb.sh` 两个不同官方脚本已有各自限定证据，另 16 个仍未验证。早期失败留在仓外原件，本结果不构成整行通过。原始日志、作业编号、机器路径和产物哈希不进入公开仓库。
