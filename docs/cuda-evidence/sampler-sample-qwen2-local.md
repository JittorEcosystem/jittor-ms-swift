# Model-generated sample data: bounded Qwen2 CUDA result / 模型生成数据采样：Qwen2 CUDA 限定结果

This selected adaptation of [Swift sample](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample) used a local Qwen2-0.5B model, two local prompts, FP32, one NVIDIA CUDA GPU, tested Swift 4.5.2 and the Transformers sampling engine. The pinned upstream link identifies the example being adapted; it does not establish that the installed runtime equals that source revision. A task-local pytest invoked `SwiftSampling.main → VanillaSampler → TransformersEngine` with `sampler_type=sample`, two sequences per prompt, and neither PRM nor ORM. It is a selected local workflow, not the original four-rank vLLM, Qwen2.5-VL-3B or remote-data recipe.

本项是 [Swift sample](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample) 的本地选定配置：Qwen2-0.5B、两条本地提示、FP32、单张 NVIDIA CUDA 卡、实跑 Swift 4.5.2 和 Transformers 采样引擎。固定上游链接只标识被适配的示例，不证明实际安装运行时与该源码修订相同。任务局部 pytest 调用 `SwiftSampling.main → VanillaSampler → TransformersEngine`，`sampler_type=sample`，每条提示生成两个序列，不使用 PRM/ORM。这不是原四卡 vLLM、Qwen2.5-VL-3B 或远端数据配方。

| Level / 等级 | Audited result / 已核对结果 |
|---|---|
| **L1** | Strict task-local pytest passed 1, failed 0, skipped 0, exit 0 on CUDA. Four JSONL output rows had exactly two IDs with two rows each, preserved original user text, nonempty assistant text, and zero backend fallback. / 严格任务局部 pytest 在 CUDA 上 1 通过、0 失败、0 跳过、退出码 0；四条 JSONL 输出对应两个 ID、各两条，保留原用户文本、助手文本非空，后端 fallback 为零。 |
| **L2** | Not established: there is no independent native PyTorch numerical or sampling reference; generated text quality is not assessed. / 未建立：没有独立原生 PyTorch 数值或采样对照，也未评价生成文本质量。 |
| **L3** | Not applicable to this inference-only sampling check; no optimizer or training state was exercised. / 此项仅检查推理采样，训练优化器状态不适用。 |
| **L4** | Not established for the original public shell/CLI recipe. The task-local pytest exercised the Swift sampling classes directly. / 未证明原公开 shell/CLI 配方；任务局部 pytest 直接调用 Swift 采样类。 |

The original task-local test, JUnit, output receipt and logs were independently matched to retained raw file hashes and a completed one-GPU terminal record. Earlier failures remain separate. This result is **partial** and does not add a full formal-task pass. The original four-rank vLLM, remote dataset, PRM/ORM, checkpoint, other models and semantic quality remain unverified. Machine-specific commands, paths, job identifiers and raw logs stay outside this repository; the source link above is provenance, not an execution receipt.

原任务局部测试、JUnit、输出回执和日志与保留的原始文件哈希及单卡完成终态分别核对。既往失败单独保留。该结果仅为**部分验证**，不增加正式整项通过数。原四卡 vLLM、远端数据、PRM/ORM、checkpoint、其他模型和语义质量仍未验证。机器专属命令、路径、作业标识和原始日志留在仓外；上述源码链接仅表明来源，不是实跑回执。
