# SGLang ARC 原例 CUDA 验收

固定 Swift 4.5.2 / `ff512877` 的 `tests/infer/test_sglang.py::test_eval` 完整原函数已通过：独立 PyTorch `251964.0` 复用，Jittor `252386.1` 为 `1 passed`，Job 与数字 Step 均 `0:0`。候选实际使用 qh06 单张 RTX 4090（物理2、逻辑cuda:0），199 个 BF16 参数与 logits 在 CUDA；观察到至少906次真实 worker 前向，fallback=0。Step 31分44秒，进程树采样峰21432MiB，仅作调度记录。

原 Qwen/Qwen2-7B-Instruct、`ARC_c`、OpenCompass、eval_limit=None、eval_num_proc=16 与生成参数不变。官方 ARC-Challenge Dev 共299行，原四选项过滤后为295条；双端295条预测非空，全部原prompt、gold与顺序逐条一致。覆盖的是完整原Dev配置，未扩展到1172条Test集。

真实评测准确率：原生87.45762711864407%，候选84.7457627118644%，差-2.711864406779668个百分点。原函数没有跨后端准确率阈值；该差异完整保留，本记录只验收原GPU功能，不授予数值或质量等价通过。无训练/恢复；原例未要求性能阈值，耗时不作为性能通过。

配置边界：SGLang0.4.6、Transformers4.51.1、sentence-transformers2.7.0、记录中的T04候选核心及任务私有OpenCompass。R4只在真实infer/eval子入口显式加载既有真实FX桥接，其余任务正文保留；推理子进程的fx_pytree_ready=true已核。旧R2/R3空报告失败保留，不计通过。此记录不认证仓库当前默认pin或未经修改的依赖栈。

[结构化证据](d-sglang-arc-original-cuda-20261209.json)包含295条身份核对、设备、数字Step、未舍入指标与原件SHA。原始模型、预测与日志留在受控证据目录；私有运行器未作为公开复现工具发布。
