# CPU 与 Ascend 集成代码交接（2026-12-07）

本任务分支汇集输入适配、隔离依赖配方、运行环境映射、资产访问、子进程生命周期和验收证据工具，以及对应的 host 契约与文档。公共默认配方、显式选择的私有验收配方和各批次实际设备证据仍分别保留来源。`full_library_support` 保持为 `false`。

`profiles/cpu-quick-teacher-math` 是保留原来源的机器本地验收配方：它含本地 Git URL 和私有 Swift pin，仅供维护者理解及复建当时环境；不属于默认安装，也不作为可直接在其他机器运行的公共配方。标准 wheel 仅打包 `jittor_ms_swift`，source distribution 的现有 manifest 不收集此 profiles 目录。原始运行目录、模型、JIT、训练输出和大型日志保持仓外存储。

本分支的 host 检查实跑为 926 通过、13 跳过、5 失败。五项为已存在的公共报告一致性检查：生成 validation 页面滞后、官方单测汇总 golden 数字滞后、公开批次数 golden 滞后，以及说明文字含内部调度 ID。相关公共报告实现、输入与原测试未因本次集成改写；失败原样保留，未通过改断言或增加计数使其变绿。它们不授予模型或设备资格，合并前须由维护者处理对应公开报告来源。

CPU/support 正式 canonical 在此次整理时仍为 v572（CPU244、NPU117、4项保留未通过、support10）。本次新 BERT demo 与 CLI 的 CPU 双臂代表性推理已独立复核；HTTP 双臂原客户端已完成请求并收尾，正式台账收录仍单独处理。BERT LoRA 训练、未完成 GKD 与新 NPU 环境尚未据此通过。独立性能/ViT 暂停历史不改写；用户另行要求的五算法画像是新测量任务。
