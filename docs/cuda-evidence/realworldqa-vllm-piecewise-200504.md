# RealWorldQA with vLLM piecewise execution on CUDA / RealWorldQA 单卡 CUDA 分段编译

The unchanged [Swift evaluation example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm/eval.sh) completed in Step `200504.0` on `cscg-qh06`, one RTX 4090, with `COMPLETED 0:0`. All 100 prediction and scoring rows had unique sample IDs, matched the first 100 official TSV labels, and contained real predictions. The scoring workbook contained 68 hits, matching the official CSV score of **0.68**.

原 Swift 脚本在 `cscg-qh06` 的一张 RTX 4090 上跑完，Step 为 `200504.0`，终态为 `COMPLETED 0:0`。100 条预测和评分的样本编号均唯一，逐条匹配官方 TSV 前 100 条标签，预测表无空值或 API 错误占位符。评分明细共命中 68 条，与官方 CSV 的 **0.68** 一致。

- vLLM 0.11.0 ran with `enforce_eager=False` and compilation level PIECEWISE. Jittor executed the recorded decoder FX regions and recorded the first-layer MLP as a CUDA Graph. The outer vLLM CUDA Graph was disabled in this adapter to keep attention and rotary effects on the current request state. The worker recorded 383 forwards, 13,716 attention calls on real requests, 280 CUDA Graph replays and zero capture refusals.
- vLLM 0.11.0 启用 PIECEWISE 编译，`enforce_eager=False`。Jittor 执行已观测的解码器 FX 区域，并在首层 MLP 记录 CUDA Graph。适配层关闭了 vLLM 外层 CUDA Graph，让注意力和旋转位置编码继续使用当前请求状态。工作进程记录了 383 次前向、13,716 次实际请求的注意力调用、280 次 CUDA Graph 重放，捕获拒绝为 0。
- The CUDA preflight verified `CosineSimilarity(0)` at `0.6000000238418579`. This scope covers the original 100-image RealWorldQA task. The earlier single-image FX run `200416.0` matched the native PyTorch/vLLM run `200390.0` on generated token IDs `[32, 13, 13727, 151645]`. Full-set native parity, video, and throughput comparisons were outside this run.
- CUDA 预检验证了 `CosineSimilarity(0)`，值为 `0.6000000238418579`。本次范围是原 RealWorldQA 的 100 张图片。此前的单图 FX 作业 `200416.0` 与原生 PyTorch/vLLM 作业 `200390.0` 生成的 token ID 一致，均为 `[32, 13, 13727, 151645]`。全样本原生对照、视频和吞吐测试仍待验证。

## Reproduction / 复现配置

- Qwen/Qwen2.5-VL-3B-Instruct, BF16, unquantized. Official RealWorldQA TSV MD5 `4de008f55dc4fd008ca9e15321dc44b7`.
- Swift 4.5.2 at `4dabd90cc9d2409e562c656a2cffb93729e1c0de` via [Swift source patch](realworldqa-vllm-piecewise-200504/swift.patch). Task-local Jittor/compat 2.0.2 at `510a3076b0c264e4ee762bf6a9a061c0310332c5` via [Jittor source patch](realworldqa-vllm-piecewise-200504/jittor.patch) on base `088593618715165c13c79db6b796e786a35a27e2`.
- Apply the [eager baseline package patch](realworldqa-vllm-eager-200113/vllm.patch) to vLLM 0.11.0, then the [observed decoder patch](realworldqa-vllm-piecewise-200504/vllm-observed.patch). The worker reads the native recorded Qwen2.5-VL decoder graph from `JT_VLLM_FULL_FX_GRAPH`. The accepted graph's SHA-256 was `40f20e35b49fd0fa6b91b5f4757a5a8d916c49fce27f7de074a13c7755abf029`.
- To capture the graph, use native PyTorch 2.8.0, vLLM 0.11.0, and one CUDA GPU with `VLLM_ENABLE_V1_MULTIPROCESSING=0`. Run the [capture script](realworldqa-vllm-piecewise-200504/observe_with_bindings.py) with the local model directory, a new output directory, and `--realworld-tsv /path/to/RealWorldQA.tsv`. The native run was Step `200390.0`.
- The run used EvalScope 1.14.1, ms-vlmeval 0.0.17, qwen-vl-utils 0.0.14, av 15.1.0, and llvmlite 0.44.0. The [local API timeout patch](realworldqa-vllm-piecewise-200504/vlmeval-local-timeout.patch) sets a 600-second read timeout on loopback requests only. Set `JT_VLMEVAL_LOCAL_READ_TIMEOUT=600`, `auto_graph_replay=0` and `JT_VLLM_OBSERVED_COMPILE=1`.
- 运行保留了原脚本 SHA-256 `049aa9d944a4114046ccffdc5d8257627b5a79da48609a25977bad876629d26d`，仅在启动层传入以下单卡容量参数。预测和评分沿用官方流程。

```text
--vllm_limit_mm_per_prompt '{"image":1,"video":0}'
--vllm_gpu_memory_utilization 0.65
--vllm_max_num_seqs 2
--vllm_max_model_len 8192
```

The launcher SHA-256 was `e4bee26829cd57821907d7da909896843860daf1aad1af198e212a30280c35d9`. The raw artifacts are retained outside the repository. 启动器和原始产物均已校验，原件保留在仓库之外。

| Artifact / 产物 | SHA-256 |
|---|---|
| RealWorldQA.xlsx | `c9621e8cc59e2d78c39f914affabb9dde763609c4c8e036ba5d261e2a4a6c7a4` |
| RealWorldQA_openai_result.xlsx | `28e57802804b2cb1bf1c2b21884d777c19f021a1dc14855dd64eea85ae787e29` |
| RealWorldQA_acc.csv | `ba77aac60acd5c67d4644ae00af515085b9cc706d4651783eaa3cd3fc78b5087` |
