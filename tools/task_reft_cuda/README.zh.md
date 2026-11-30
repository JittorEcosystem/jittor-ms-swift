# 单卡 RTX 4090 ReFT 训练

运行器使用固定位点的 MS-Swift ReFT 脚本、Qwen2.5-7B-Instruct 权重
和 `swift/self-cognition` JSONL。请使用各资产的本地副本。旋转初始化
夹具和运行产物都保存在仓外。

准备独立的原生 PyTorch 和 CUDA Jittor 环境，通过 `REFT_NATIVE_PYTHON`、
`REFT_NATIVE_PYTHONPATH`、`REFT_JITTOR_PYTHON` 和
`REFT_JITTOR_PYTHONPATH` 提供解释器与依赖的绝对路径。两套环境均使用
PyReFT 0.0.7 和 PyVene 0.1.8。候选用 CUDA 13，Jittor 与 compat 2.0.2
基于 `4b92e2e735942dc234b80c2c058a1092a4bfe7fb` 应用
[已发布的任务补丁](../../docs/cuda-evidence/reft-201194/jittor.patch)。
候选 Python 依赖沿用下游锁定版本。运行前为该环境设置 CUDA 工具链和
Jittor 编译缓存。

```bash
tools/task_reft_cuda/run.sh fixture "$SWIFT_SOURCE" "$MODEL_DIR" "$DATA_JSONL" "$RESULTS"
tools/task_reft_cuda/run.sh epoch "$SWIFT_SOURCE" "$MODEL_DIR" "$DATA_JSONL" "$RESULTS"
tools/task_reft_cuda/run.sh resume "$SWIFT_SOURCE" "$MODEL_DIR" "$DATA_JSONL" "$RESULTS"
```

`fixture` 导出原生初始旋转基和干预权重。可设置
`T04_REFT_NATIVE_ROTATION_FIXTURE` 复用已生成的初始化夹具。
`epoch` 对照 1,000 个微批，并在独立进程中重载 Jittor adapter。
`resume` 在两步连续训练中保存第 1 步，由独立进程使用同一两步调度
从该点续训。两项先运行原生 PyTorch，采用 eager attention、官方 Qwen
模板和串行数据读取。
