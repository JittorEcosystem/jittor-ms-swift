# 开发与维护

[English](development.en.md) · [README](../README.md)

先分流：通用计算修 Jittor，Torch 公共语义修 compat，只有 Swift 私有断点才考虑 adapter。`jittor_ms_swift` 检查配套版本，训练循环由 Swift 负责。

```bash
python tools/run_host_tests.py
python tools/upstream_inventory.py
python tools/check_support.py
python tools/support_matrix.py
python -m build --outdir "$STATE/artifacts"
python tools/check_package.py --artifacts "$STATE/artifacts"
```

升级先从干净的官方固定提交导入 tests 与 swift 原文、许可证和来源树，再更新锁、注册表和支持范围。完整文件集合须一致，不得为掩盖篡改刷新哈希。新条目默认待验收；已验收来源变化和条目删除都要求显式复核。CI 自动检查缺行、双语生成表、负向控制与打包。

维护分母时保留各轴；支持需要同源码/同版本/同设备的真实 oracle 证据。未测功能保持 unverified。原始输出、日志、模型、缓存放外部状态目录，不提交日期结果树。上游首次 JIT 串行，测试与测速使用独立缓存。

历史依据见[主仓报告](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/results/2026-10-15-swift-trainer-installed-source.md)，配方变更、源码、Torch语义、训练器选择和平台变化都触发复验。

示例发现读取固定提交的完整 `source-tree.json`，包括 shell、Python 和 notebook。按任务目录归组，硬件变体归入对应任务。升级时审查中英文任务说明；未分类的新脚本必须使清单检查失败。用 `python tools/support_matrix.py --update` 同步生成支持表和验证文档。
