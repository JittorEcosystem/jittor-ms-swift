# 原 pixels 完整 vision24：显式 benchmark=False 限定阶段

关联固定 MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf`、`OpenGVLab/InternVL3_5-1B-HF`。Step `262800.0` 在 1 张 RTX 4090 上 COMPLETED/0:0，Step 21秒、Job 22秒；耗时不作 L4。本批只登记原 pixels → 完整 24 层视觉塔及原 `model.layernorm` 的限定组件阶段，不新增官方 L1/L2/L3/L4 或完整节点计数。PR37 的封存 Native embedding 条件 encoder 结果直接复用，没有重跑。

**必要条件是正常公共设置器 `torch.backends.cudnn.benchmark=False`。** 设置前公共 Torch 值已经为 False，但底层 Jittor benchmark 为 -1；显式赋值后变为 False／0。其余记录的 deterministic、TF32、auto_flush、async、profiler 标志均未变。这不是公共默认策略已经修复或默认安装已认证；默认映射仍待处理。保留匹配的 `sdpa` 入口，不认证默认 attention 路由。未替换模型 forward 或数学函数，没有 hooks／profiler，也没有额外 seed。

原 `[5,3,448,448]` 五 tile BF16 pixels、436 个 CUDA BF16 参数、原配置和无 buffers 均保留。所有实际参数值与 checkpoint 逐字节核对，展开 FP32 聚合 SHA256 为 `3f132f38c08d8bc8cc9637b346ec53770b8b530e8aca534b015097715519b492`；原 checkpoint SHA256 为 `11effd1da2fc0929957d56de4129d1e7d2aed044ea878d40bf83e95b63d38b39`。本次从原 pixels 执行完整视觉模型，包含候选 patch Conv／embedding，没有绕过前缀。

| 分支 | 原始位型独立复核 | 可据此认定的范围 |
|---|---|---|
| 显式 benchmark=False，两次完整视觉运行 | 各 `[5,1025,1024]`、10,496,000 字节 BF16，与复用 Native `259411.1` 及封存 gold 全部逐字节相同，包含 signed zero；两次彼此相同，max_abs0。 | 仅这份真实输入、参数、运行策略下的完整 vision24＋原 final LayerNorm。 |
| 旧默认策略 `262353.1`，两次完整视觉运行 | 每次 4,896,714 个值不同，2,562,698 个值超原 `.01/.01`，max_abs57.375。 | 历史失败保留，不改记默认策略通过。 |

两次新输出 raw BF16 SHA256 均为 `b2bb0e11b1f625065cb20d446461e678dc6731ad8c6033300ce344714a034f45`，展开 FP32 SHA256 均为 `90893e57850d92670577e3350396dd7a8a1b5c54450b1d1893a3cafd8a7b716f`；两份 raw 合计 20,992,000 字节。独立 CPU 审计直接比较原始位型，不是仅由最大误差0推断。Native 基线未重跑。

两次遍历合计 48 次 FA2 命中、miss/cast 均为空、backend fallback0，单一当前 core。候选是未发布私有 tree `dc1870a50a69fe6df7e55cf8f96c2f7135e41aeb`，实际 core SHA256 `746f2f652326253c162ed010d5f4ca70d84a54a403cc80c95eeb6ad74c7fbdd5`；不是可安装 commit。FA2 复用已核验的现有 ELF，不声称从 DC 新重建。没有执行 projector、语言塔或生成，不能据此授予官方整模型 L2、整个 core 可发布结论或默认安装支持。

配套 `262773.0` 在同一显式策略下，原 patch Conv 配置的 module／repeat／functional／no-bias／separate-bias 五份数组共 52,428,800 字节均逐字节 Native。它支持这份配置的策略差异解释，不泛化所有 Conv；独立审计 SHA256 为 `4ec84fe0d3a6c8c81e00172fbce809b469add9a7941bead3a70a6670a2cf2123`。

17 个归档成员完成独立两次 SHA 读取，manifest SHA256 为 `268bec715c837b796dd7337af0d1a278b6ffdba207d6000e924f665435c12218`；独立 raw 审计 SHA256 为 `7e0bd5acbb9c010f6c55d4312b414431b37bb23ac2005381ce22b19bb5edc5ca`。完整 Jittor-home 与 whole Torch-runtime 根已归档，archive_exit0／lock_acquired1；这不等于全部外部依赖可迁移重用，也不补造旧批次缺失的 fresh FA2 资产。原始数组、日志、模型与缓存留在仓外。详见[结构化证据](b-hf-pixels-vision24-benchmark0-stage-20261214.json)。原 L1、所有等级／完整节点计数、源码库存、默认依赖 pins 及既有失败保持不变。
