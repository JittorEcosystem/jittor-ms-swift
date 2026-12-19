# RealWorldQA 十题质量复测

`tests/eval/test_eval.py::test_eval_mllm` · Qwen2.5-VL-3B-Instruct · VLMEvalKit · 1 × RTX 4090

| Step | CUDA | HTTP 200 评分前 / 后 | Overall |
|---|---|---:|---:|
| PyTorch `250619.0` | cscg-qh13 | 10 / 0 | 0.7 |
| Jittor `254758.0` | cscg-qh11 | 0 / 71 | 0.0 |
| Jittor `280202.0` | cscg-qh04 | 10 / 0 | 0.7 |

历史候选日志在评分和服务关闭提示之后才出现首条成功响应。复测沿用 Swift `a318bf5d` 与 Jittor `e436258b`，使用已有的本机回环请求适配，将读取超时设为 1,200 秒。直接从 `ff512877` 同摘要测试文件读取评测参数并调用 eval_main，保留前十题、温度 0.1、生成上限 128 和原评分器。此次未重跑 pytest。

逐行核对题目、预测和计分表，索引 1 至 7 答对，0、8、9 答错。原生仅核实汇总分，未验证答案逐题一致。采样显存峰值 9127 MiB。历史两端 L1 和固定版完整验收计数不变。见[校验记录](g-astra2-realworldqa-20261220.json)。
