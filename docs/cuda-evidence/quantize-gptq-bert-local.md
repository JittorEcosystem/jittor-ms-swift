# Chinese BERT GPTQ export on CUDA / 中文 BERT GPTQ 的 CUDA 导出

Both runtimes executed the original [Swift BERT GPTQ shell script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/gptq.sh) with cuDNN SDPA on one RTX 4090. The inputs were the original Chinese BERT model, the original LoRA adapter and a checksum-verified local snapshot of the original JD calibration data. The [Jittor CUDA implementation](https://github.com/King-Wood-Shen/jittor/commit/ac7c108782e1f37c6a3a02dfe84139b047c793cf) used independent export and reload processes.

两端在单张 RTX 4090 上使用 cuDNN SDPA，执行 [Swift 原版 BERT GPTQ shell 脚本](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/gptq.sh)。校准沿用原中文 BERT、LoRA 和经过校验的原京东数据快照。[Jittor CUDA 实现](https://github.com/King-Wood-Shen/jittor/commit/ac7c108782e1f37c6a3a02dfe84139b047c793cf)在独立进程中导出和重载。

<a id="cudnn-sdpa"></a>

| Check / 检查 | Result / 结果 |
|---|---|
| Independent 4-bit exports / 独立 4-bit 导出 | All 417 persisted tensors matched byte for byte, including 72 groups of qweight, qzeros, scales and g_idx. / 417 个持久化张量全部按字节一致，含 72 组 qweight、qzeros、scales 和 g_idx。 |
| Classification and logits / 分类及 logits | Both prompts matched with labels [1, 0]. Mean absolute error 0.000061 and relative L2 0.000379, each below 0.10. / 两条输入的标签一致，均为 [1, 0]。平均绝对误差 0.000061，相对 L2 0.000379，均低于 0.10。 |
| Device / 设备 | Zero backend fallbacks across merge, export and reload. Jittor reported 0.77 GiB peak reserved during export. / 合并、导出和重载均零回退。Jittor 报告导出显存预留峰值为 0.77 GiB。 |

The result covers the cuDNN SDPA configuration. The default FlashAttention path has a remaining numerical difference. / 结果覆盖 cuDNN SDPA 配置。默认 FlashAttention 路径仍存在数值差异。
