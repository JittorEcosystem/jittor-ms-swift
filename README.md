# Jittor ms-swift

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **ms-swift** 提供 **Jittor + jittor.compat** 配套与验证。保留官方 `swift sft`、`swift rlhf` 和 Python API；当前无需 Swift 私有补丁。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| ms-swift | 4.5.2（固定官方提交） |
| Jittor / jittor-compat | 2.0.2 |
| Transformers / PEFT / Accelerate | 4.56.2 / 0.17.1 / 1.10.1 |
| TRL | 0.21.0（独立配方） |
| 本集成包 | 2.0.0.dev1（开发版） |

本仓提供 host 工具与来源契约检查；Jittor CPU/CUDA/ROCm/Ascend 仍待验收。详见[功能与芯片支持](docs/support.md)。
缓存数据集 CUDA 的单项运行记录见[限定配置验证](docs/cached-dataset-runtime.md)；不改变总体硬件支持状态或当前 77236a pin。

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
