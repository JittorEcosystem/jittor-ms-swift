# RealWorldQA on one CUDA GPU / RealWorldQA 单卡 CUDA 功能验收

The [fixed Swift example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm/eval.sh) completed in Slurm step `200113.0` on one NVIDIA GeForce RTX 4090. The official 100-sample run produced 100 distinct nonempty predictions and exited `COMPLETED 0:0`. The VLMEvalKit exact-match result was **0.67**, and summing the recorded hit flags gave **67/100**. The prediction and scoring files contained the same sample IDs and labels.

固定 Swift 示例在单张 NVIDIA GeForce RTX 4090 上执行，Slurm Step 为 `200113.0`，终态为 `COMPLETED 0:0`。官方 100 样本评估包含 100 条唯一且非空的预测。VLMEvalKit 精确匹配评分为 **0.67**，逐条汇总评分明细为 **67/100**。预测表与评分明细的样本编号和标签一致。

## Selected configuration / 选定配置

- Qwen/Qwen2.5-VL-3B-Instruct, BF16, unquantized; RealWorldQA TSV MD5 `4de008f55dc4fd008ca9e15321dc44b7`.
- Swift 4.5.2 (`4dabd90cc9d2409e562c656a2cffb93729e1c0de`), task-local Jittor/compat 2.0.2 (`4a7de7b85fca354041cd9725beae40dcdf684359`), vLLM 0.11.0, EvalScope 1.14.1, ms-vlmeval 0.0.17, qwen-vl-utils 0.0.14, av 15.1.0, Numba 0.61.2 and llvmlite 0.44.0.
- Jittor CUDA SM89, CUDA toolkit 12.2, backend fallback policy set to error. The task uses Jittor CUDA tensor math for vision RoPE, MRoPE and repetition penalties. The sampler used its tensor implementation without FlashInfer. These are performance boundaries.
- The upstream shell file was unchanged (SHA-256 `049aa9d944a4114046ccffdc5d8257627b5a79da48609a25977bad876629d26d`). The launcher appended:

```text
--vllm_enforce_eager true
--vllm_limit_mm_per_prompt '{"image":1,"video":0}'
--vllm_gpu_memory_utilization 0.65
--vllm_max_num_seqs 2
--vllm_max_model_len 8192
```

Apply the [Swift patch](realworldqa-vllm-eager-200113/swift.patch) to the fixed example source, the [core patch](realworldqa-vllm-eager-200113/jittor.patch) to Jittor base `088593618715165c13c79db6b796e786a35a27e2`, and the [vLLM patch](realworldqa-vllm-eager-200113/vllm.patch) to the task-local vLLM package overlay. The successful launcher hash was `37b22c1e0d3909a6209653f81e3461c4d3108fd0381a062b1788a4c05d9a5b0c`.

## Scope and artifact integrity / 范围与产物校验

Selected CUDA functional execution and public Swift workflow passed. The score recomputation checks the official output; independent PyTorch parity, default vLLM compilation, video inputs and performance remain outside this claim. Training and resume do not apply. The run includes request retries, so HTTP response totals are not the sample count. Raw files are retained outside the repository.

仅验收该单卡图片配置的 CUDA 功能及公开 Swift 工作流。分数复算核对的是官方产物；独立 PyTorch 数值对照、默认 vLLM 编译、视频输入和性能均未纳入本次验收。纯评估不适用训练续跑。请求含重试，样本数以预测表为准。原件仓外保留。

| Output / 产物 | SHA-256 |
|---|---|
| RealWorldQA.xlsx | `eadde709f33908deafb4126ca1c3fbb7e5d78a4bc0c5c4a32e82a0b4023c6348` |
| RealWorldQA_openai_result.xlsx | `d1ab248adb9d42cac5255841954457c80624957f5b062c80685c1e6a0d904508` |
| RealWorldQA_acc.csv | `8c0c40b1647518cdcb0a5cd7b2ec03b81a4de318e040d0d6d9e2dbc9537435ae` |
