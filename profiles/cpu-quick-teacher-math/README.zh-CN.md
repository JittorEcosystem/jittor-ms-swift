# 匹配 CPU 工具单测的依赖配方

此隔离配方保留已接受的 teacher、math、multi-teacher 依赖版本及确切 ms-swift 673 源码。Core 与 Compat 绑定 Root 已审查的 CPU 提交 `5ca3f81835542e533d3c96d63e68def471828547`，其中整合公开 Core `3e45bdc72e747af03e80dddfb2aca9b414b9e178`。复用已接受的 Native prefix 及其原始证据，仅在全新 prefix 中通过普通 pip resolver 安装 Candidate。

安装必须保留 pip 报告、`pip check`、完整分发清单及 RECORD。Root 核对 Native/Candidate 共有分发的版本一致、保护旧已接受 prefix，并核验 Compat 正式交付 Torch shim 的显式归属，不改写 RECORD。确切相对符号链接共享配方注册表，以及物理 wheel 与 Jittor namespace 的身份检查。依赖配方和安装成功本身不授予原单测、模型、数据集、训练、设备或性能资格。
