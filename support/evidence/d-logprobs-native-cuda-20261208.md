# D 组 logprobs 原生 CUDA 参考阶段

> 2026-12-09 更新：本文是此前原生参考阶段；候选两条原函数现已完成，见[后续验收](d-logprobs-original-cuda-20261209.md)。本历史页不重复增加计数。

[中文](d-logprobs-native-cuda-20261208.md) · [English](d-logprobs-native-cuda-20261208.en.md)

本批仅登记独立原生 PyTorch 的两个完整官方函数执行通过。Jittor 独立侧仍未完成，不增加双后端通过数，也不计完整节点验收、概率数值对照或性能通过。先前 32-token 容量探针不计官方通过。

固定上游为 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_logprobs.py)。原测试体 SHA-256 为 `325e97af184702af9c09867a5cb77c174f8ff2f3d7b47a86b8662ad706d2ee12`。模型为 Qwen/Qwen2-7B-Instruct，版本 `39693e977abe9d530648468641ad032a02ba93f7`，BF16；四分片共 15,231,271,872 字节，在每个正式 Job 内完整验签。私有 pytest fixture 仅复用原模块 `_prepare('transformers')`，其 SHA-256 为 `f4f0d75a999b812f05d62eb5ba917b22ef344c43ebc77361630ba65abba09d7b`；该夹具不在默认安装中。

| 官方 node ID | 原生 Step | 原例消费结果 | JUnit | 实际 GPU |
|---|---|---|---|---|
| `tests/infer/test_logprobs.py::test_infer` | `247332.0` | 两条非空回复，367 个生成 token | 1 passed | qh09，1 张 RTX 4090，Slurm 物理索引 6 |
| `tests/infer/test_logprobs.py::test_stream` | `247338.0` | 仅消费首条流，324 个生成 token | 1 passed | qh09，1 张 RTX 4090，Slurm 物理索引 6 |

两项 Job/Step 均 COMPLETED 0:0。保留原 RequestConfig：temperature=0、logprobs=True、top_logprobs=2，max_tokens 未设置，流式项保留 stream=True。正式载荷未加载 32-token 停止插件。原生加载日志明确 BF16 与 device_map=cuda:0；受监控 scorer 进程各采样到 15,262 MiB GPU 占用，采样峰值可能漏掉瞬态。未逐参数或逐 logits 插入设备探针，未单独记录 EOS ID 或每请求生成长度；不据此声称原始概率值或跨框架数值对齐。

流式原函数只消费 gen_list[0]，另一条 coroutine 未 await 的原警告保留，不扩展为第二条流或异步 API 通过。运行环境/fixture 条件、未消费边界和旧失败均保留。无训练/恢复或性能 benchmark 验收；速度和采样显存仅作后续调度参考。

冻结验收回执 SHA-256 为 `3ca2a2e28dbcdc953c6700e12cc5dd9bacc408e75a97102e64edc13d2c995f04`。原始 JUnit、console、资产及进程监控回执仓外保存。对应 JUnit SHA-256 分别为 `3372f4b36ff298e6caee424907790b39c9787a0b5fd23f4862da61df40e9d0f8`、`2a7db6e76b9b6dd8dbc86785cff7b699f53e4aa2cf3e3faa510c3a28fb00d6f4`。
