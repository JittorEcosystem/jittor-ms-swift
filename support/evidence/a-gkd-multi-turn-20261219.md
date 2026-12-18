# test_multi_turn · CUDA L1

`tests/train/test_gkd.py::test_multi_turn` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `79ba2882b0d60acb68b17ee07c13340a0c9c8de8b992837ec47d97c0929a601f`

两端均使用 Qwen2.5-0.5B 学生模型、Qwen2.5-1.5B-Instruct 教师模型和原始 Alpaca 英文数据。保留两轮上限、每次最多 256 个词元、两次采样、批量 2 和梯度累积 1。候选复用原生资产校验器，按原例训练 99 步。

候选在第 50 和 99 步分别保存检查点。零卡归档步骤 277249.4 和 277249.5 各核验 336 个有限张量，其中 168 个 LoRA B 张量均非零。277249.1 至 .3 只读检查编译进度。训练与推理使用 CUDA，原例默认在 CPU 合并 LoRA。末次评估损失为 0.06409489。候选记录了 TRL 接口迁移和数据加载器使用单线程预取代替子进程的警告。

checkpoint-99 SHA-256 `613310466f410cc1bc10a939c887674c16236ac71dd7161b6766b6a4ae026999` · JSONL SHA-256 `c83b713417607fe93c3413a4c9eaa4b7e9df5a40f8c8f16e1b900910e8cfa3d4`

`AI-ModelScope/alpaca-gpt4-data-en#200` · `math_tip_trick` · LoRA

| 框架 | Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch | 248405.0 | cscg-qh17 · 1 × RTX 4090 | 1195.558 | `5109617d097ee45484dae5d4d3efbf55c394a5d142fe423e635c6e4638803651` |
| Jittor 2.0.2 | 277249.0 | cscg-qh06 · 1 × RTX 4090 | 8478.362 | `4f7bc48f5449e1a98fe063ed08ee9bd11ea57e24f4bab19de43062c2d16609f9` |

原始用例在两端各通过一次，无错误、跳过或预期失败。候选 532 份上游源文件在执行前后摘要一致，后端回退计数为零。仅登记功能通过，未验收逐步数值、恢复或性能对齐。

[Jittor 0fd619188](https://github.com/King-Wood-Shen/jittor/commit/0fd619188d0beb30150695b7826ea88a9d10ecbf) · official.json SHA-256 `ddd9dd6e155ad26cc8df41f1f9e04df74f29d05def310039712321a39cfd72f0`
