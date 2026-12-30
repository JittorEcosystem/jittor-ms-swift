# Ollama export: completed fixed-link CPU Modelfile case

This completes the single export entrypoint in the fixed [public Swift Ollama export example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/ollama.sh), within CPU Modelfile generation. The script names Qwen/Qwen2.5-1.5B-Instruct; the run used a complete local copy of the same public model, with matching model weights, configuration and tokenizer. Both invocations used Swift at ff512877 with explicit `--model_type qwen2` and `--template qwen2_5` to resolve ambiguity in the local model directory name. The candidate used a task-local Jittor compatibility runtime; the reference used independent native PyTorch Swift.

The two export programs exited zero. Their 516-byte Modelfiles matched byte for byte, including the local-model `FROM` directive, template, and generation parameters. The raw artifact manifest was verified. The comparison supports this CPU/meta Modelfile export path: CUDA was disabled for the candidate and the program used **zero GPUs**, despite a one-GPU compute allocation. It does not establish CUDA execution.

The earlier zero-GPU resource request was denied before allocation. Two later attempts failed because the local model directory did not uniquely determine the model type or template; these failures remain in the private original record. The accepted configuration added explicit type and template flags without changing the public example or model fixture. The linked script produces a Modelfile and prints separate Ollama instructions; GGUF conversion, `ollama create`, `ollama run` and serving are outside this export case and were not tested. The NVIDIA/CUDA support cell remains unverified.

## 原始脚本复验 · Original CLI verification

2026-12-30 在同一离线目录依次执行上述固定版本的原脚本。模型 ID 对应已逐文件核验的本地模型副本，未增加模型类型或模板参数。原生 PyTorch 和独立 Jittor 候选均退出 0。导出器指定 `device_map='meta'`，未分配或使用 GPU。两份 489 字节文件的 FROM 均指向已核验模型，模板、停止符和生成参数逐字节一致。路径是文件内容的一部分，所以仅在同一工作目录内比较。未验证 CUDA 推理、GGUF 转换、Ollama 建模或服务。

On 2026-12-30 both environments ran the unchanged pinned script sequentially from the same offline directory. The model ID resolved to a verified local copy. Neither invocation supplied model type or template overrides. Native PyTorch and the isolated Jittor candidate both exited zero. The exporter sets `device_map='meta'`. No GPUs were allocated or used. The two 489-byte files pointed to the verified model and matched byte for byte, including the template, stop tokens and generation parameters. The absolute path in FROM makes the digest specific to that directory. CUDA inference, GGUF conversion, Ollama creation and serving remain unverified.

```sh
swift export --model Qwen/Qwen2.5-1.5B-Instruct --to_ollama true --output_dir Qwen2.5-1.5B-Instruct-ollama
```

候选环境采用 [Jittor 兼容层修复](https://github.com/King-Wood-Shen/jittor/commit/681d7673d20795a21a7a29c6fb0e893f30eb0f79)。首次导出在载入无存储参数时触发计算，修复赋值后又发现无梯度上下文中创建可训练参数会触发 detach。修复后两端各通过 5 项定向回归。该结果限定于上述候选环境。

The candidate used the [Jittor compatibility fix](https://github.com/King-Wood-Shen/jittor/commit/681d7673d20795a21a7a29c6fb0e893f30eb0f79). The first failure came from updating absent storage. Fixing assignment exposed a second failure when a trainable parameter created under no_grad triggered detach. Both runtimes passed five focused regression cases. This record applies to the patched runtime only.

| SHA-256 | Digest |
|---|---|
| ff512877 examples/export/ollama.sh | `ba0822a421a5d35f438073cf827d7ea07b5748ea311e65bf3ca7b80eeb3bdb63` |
| model.safetensors | `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` |
| Modelfile × 2 | `9830b24538bdc79644610c882c7c36b208e82f477d8cde6732fd666f702a8e11` |
| Bytes after first newline | `6969b3fb2a52970b3ed677c734fc3a0d5e1b8dd9d09eb89ee955bfb31629710d` |
| Native export log | `e7cea1553816c9f15175fe6cd56de2a1591b79c3cab4990fc4a0f647766edae1` |
| Candidate export log | `a4194f256c9a08842c93f29d3b46eb87e2d3bde5c9d009075cc8421ab411271e` |
