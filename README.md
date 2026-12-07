# Jittor ms-swift

[最新 CUDA 限定测试结果（2026-11-09）](docs/cuda-results-20261109.md)

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **ms-swift** 提供 **Jittor + jittor.compat** 配套与验证。保留官方 `swift sft`、`swift rlhf` 和 Python API；当前无需 Swift 私有补丁。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| ms-swift | 4.5.2（固定官方提交） |
| Jittor / jittor-compat | 2.0.2 |
| Transformers / PEFT / Accelerate | 4.57.6 / 0.17.1 / 1.10.1 |
| TRL | 0.26.2（独立配方） |
| 本集成包 | 2.0.0.dev1（开发版） |

各设备的已测配置、对应测试结果及待核状态见[功能与芯片支持](docs/support.md)。主机工具检查与设备验收分别登记。
REAL 的 [RTX 4090 实测与暂停记录](docs/cuda-evidence/real-4090-run.md) 已公开。REAL 和 FIPO 因 48 小时运行预算不足，暂缓全量验证。

**HW / Ascend：19 项官方任务直接复用，另有 1 项 Ollama 导出流程；新仓对应测试仍待核。** 原配置、源码版本及剩余缺口见[HW 状态与交接](docs/legacy-ascend-hw-handover.md)和[复用证据索引](support/ascend-direct-reuse.json)。646 个无法找回的历史条目继续保留为缺失。
缓存数据集 CUDA 的单项运行记录见[限定配置验证](docs/cached-dataset-runtime.md)；不改变总体硬件支持状态或当前 507742d pin。

## 开始使用

1. 按[安装与运行](docs/quickstart.md)安装固定配套并启用 Jittor 前端，无需手动补丁。
2. 使用[官方教程](docs/upstream-guide.md)，保持原 API 和命令。
3. 按[测试](docs/testing.md)核验，再按[测速指南](docs/benchmarks.md)测量真实 SFT 训练步。

## 文档

| 我要做什么 | 入口 |
|---|---|
| 安装与运行 | [安装与运行](docs/quickstart.md) |
| 测试与验收 | [测试与验收](docs/testing.md) |
| 功能与芯片支持 | [功能与芯片支持](docs/support.md) |
| 查看 HW / Ascend 最新状态 | [HW 状态与交接](docs/legacy-ascend-hw-handover.md) |
| 查看选定配置与执行证据 | [验证记录](docs/validation.md) |
| 缓存数据集 CUDA 实际运行 | [限定配置验证](docs/cached-dataset-runtime.md) |
| 真实训练步测速 | [真实训练步测速](docs/benchmarks.md) |
| 开发与维护 | [开发与维护](docs/development.md) |

## 仓库结构

```text
jittor_ms_swift/    版本检查，无 runtime patch
upstream/           固定官方测试、静态源码与来源校验
tests/              本仓工具契约
examples/           最小接入示例
support/            功能范围、证据和模板
tools/              测试、测速和维护工具
docs/               用户与维护者文档
```

每个下游项目独立维护；通用计算能力修回 Jittor，Torch 公共语义修回 compat。本仓维护 Swift 集成与验证工具。

[许可证](LICENSE.txt) · [官方 ms-swift](https://github.com/modelscope/ms-swift)
