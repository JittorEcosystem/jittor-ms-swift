# Language-model evaluation: fixed GSM8K 100 cases / 语言模型评估：固定 GSM8K 100 条

The fixed [vllm.sh](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/vllm.sh) and [sglang.sh](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/sglang.sh) both select `Qwen/Qwen2.5-1.5B-Instruct`, OpenCompass GSM8K, `--eval_limit 100`, and their respective inference backend. The official scripts were unchanged. The tested Swift runtime was a separate adapted snapshot, so this result does not certify the unchanged Swift runtime at that commit or the repository default stack. Both selected runs used BF16 on one NVIDIA CUDA GPU.

固定版本的 [vllm.sh](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/vllm.sh) 与 [sglang.sh](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/sglang.sh) 原样选择 `Qwen/Qwen2.5-1.5B-Instruct`、OpenCompass GSM8K、`--eval_limit 100` 和各自推理后端。实跑 Swift 为另一个任务局部适配快照，因此不认证该提交下未修改的 Swift 运行时或仓库默认集成栈。两组选定运行均为单卡 NVIDIA CUDA、BF16。

| Official entry / 官方入口 | Original Swift evaluation / 原 Swift 评估 | Enclosing result / 外层结果 | Scope / 范围 |
|---|---|---|---|
| `vllm.sh` | Exit 0; 100 predictions; readable accuracy 59.00 / 退出 0；100 条预测；准确率 59.00 | Failed after evaluation: the task-local receipt parser rejected OpenCompass's numeric string `"59.00"` / 评估后任务局部回执解析器拒绝数字字符串，外层失败保留 | Selected vLLM CUDA configuration / 选定 vLLM CUDA 配置 |
| `sglang.sh` | Exit 0; 100 predictions; readable accuracy 59.00; fallback 0 / 退出 0；100 条预测；准确率 59.00；fallback 0 | Exit 0 with an isolated SGLang 0.5.9 dependency patch / 使用隔离的 SGLang 0.5.9 依赖补丁后退出 0 | Selected patched SGLang CUDA configuration / 选定的补丁版 SGLang CUDA 配置 |

The SGLang run used a task-local overlay of the pinned SGLang 0.5.9 package. To reproduce this runtime difference, apply [the exact source patch](sglang-0.5.9-repetition.patch) with `patch --batch --fuzz=0 -p1` at the package root, then place the patched package ahead of the unmodified installation on `PYTHONPATH`. The patch changes repetition-penalty handling for prompt and generated token IDs; it is not an upstream or default Swift change. The earlier unpatched backend failed and remains a failed result. The original vLLM evaluation was successful, while its enclosing validation step remains failed; parsing the numeric metric as a finite number fixes only the receipt parser, without changing predictions or the measured score.

SGLang 运行把固定 SGLang 0.5.9 包复制到任务独立的覆盖目录。在包根目录以 `patch --batch --fuzz=0 -p1` 应用[准确源码补丁](sglang-0.5.9-repetition.patch)，并把补丁包置于未修改安装之前的 `PYTHONPATH`，即可复现这一运行时差异。补丁调整提示词与生成 token 的 repetition penalty 处理，不是上游或默认 Swift 改动。此前未打补丁的后端失败保留。vLLM 原 Swift 评估成功，外层验证步骤仍记失败；把数字指标作为有限数字解析只修回执解析，不改变预测或分数。

The fixed scripts require functional inference, 100 predictions and a readable evaluation metric. Exact token-by-token agreement and a separate 1,319-sample extension are outside these scripts. Evaluation has no training/resume state. No synchronized performance or default-stack claim is made. Raw run logs and machine-specific commands remain outside this repository.

固定脚本要求推理流程、100 条预测和可读评估指标；逐 token 完全一致与另行 1319 条扩展不属于这两条脚本。评估无训练/恢复状态，不声明公开同步性能或默认集成栈通过。原始日志和机器专属命令留在仓外。
