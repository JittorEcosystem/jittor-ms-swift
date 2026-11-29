# Official vLLM inference on CUDA / 官方 vLLM 推理 CUDA 验收

[Official Swift recipes / 官方 Swift 脚本](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm)

| Recipe | Model | RTX 4090 topology | Context / output limit | PyTorch Step | Jittor Step |
|---|---|---|---:|---|---|
| `mllm_tp.sh` | Qwen2.5-VL-3B-Instruct | TP=2 | 32768 / 2048 | `210015.0` | `212125.0` |
| `dp_tp.sh` | Qwen2.5-7B-Instruct | DP=2 × TP=2 | 8192 / 2048 | `212787.0` | `213915.0` |
| `mllm_ddp.sh` | Qwen2.5-Omni-7B | DP=2 | 8192 / 2048 | `213553.0` | `213965.0` |

All six steps exited zero. Each pair processed four distinct matched requests and produced four nonempty results per backend. The audio pair shared a local four-record manifest extracted from the original AISHELL validation CSV and ZIP, with the Swift transcription prompt and space-stripped labels. The ModelScope dataset interface returned only the training split during this validation. Request matching uses prompts and labels. Generated text equality and full official dataset runs are outside this evidence. The 80B MTP recipe was deferred.

六个 Step 均以退出码 0 结束。每组核对四条不同的请求，PyTorch 与 Jittor 各输出四条非空结果。音频两端使用同一份本地清单，从原 AISHELL validation CSV 和 ZIP 提取四条音频，保留 Swift 转写提示及去除空格的标注。本轮 ModelScope 数据接口只返回 train split。请求对照按提示与标注进行，生成文本逐字一致和官方全量数据待验，80B MTP 暂缓。

## Runtime / 运行配置

- Native PyTorch 2.11.0 with CUDA 13.0 and vLLM 0.21.0. Jittor 2.0.2 with the Torch shim and vLLM 0.29.0.
- Jittor used eager execution, disabled automatic graph replay, used the Triton backend for vLLM attention, and budgeted 640 MiB of KV cache per GPU. Observed capacity was 36,400 tokens for image TP and 11,696 tokens for audio DP. The text candidate used a 0.75 GPU reservation fraction.
- Keep the original model IDs, context limits, generation caps and rank topology. Limit validation to four examples with `--val_dataset_sample 4` and use a separate result path per run. Audio uses the same local manifest for both runtimes. Preserve the script's FlashAttention path for audio.
- The [runtime helpers](../../tools/official_vllm_cuda/) include the host control group, device subgroup gather, rank result aggregation, worker adjustments and [result coverage check](../../tools/official_vllm_cuda/compare_inference_rows.py). Add the relevant hook directory to `PYTHONPATH` before launching Python. Use `ipc-registry-hook` for text TP and `ipc-audio-hook` for audio. Use `vllm_cpu_worker_subgroup.SubgroupWorker` for text and `vllm_cpu_worker_mrope_v3.MropePositionWorker` for the multimodal cases. For distributed Swift inference, launch `infer_rank_results.py` with Jittor NCCL and the original rank count.

Jittor 使用 eager、关闭自动图回放，vLLM 注意力使用 Triton。每卡 KV cache 预算为 640 MiB，图像 TP 和音频 DP 实测分别可容纳 36,400 和 11,696 tokens。文本候选的 GPU 预留比例为 0.75。适配代码包含主机控制组、CUDA 子组 gather、结果汇总以及请求覆盖检查。
