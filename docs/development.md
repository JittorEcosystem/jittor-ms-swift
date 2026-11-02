# 开发与维护

[English](development.en.md) · [README](../README.md)

先分流：通用计算修 Jittor，Torch 公共语义修 compat，只有 Swift 私有断点才考虑 adapter。目前该集合为空，`jittor_ms_swift` 只提供配套版本检查，没有 module-patch entry point，不修改训练循环。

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

历史依据见[主仓报告](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/results/2026-10-15-swift-trainer-installed-source.md)，不重新标注为当前通过；配方变更、源码、Torch语义、训练器选择和平台变化都触发复验。
