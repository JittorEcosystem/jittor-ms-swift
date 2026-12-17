# Nemotron 官方单测：限定 CUDA 配置完整验收

`tests/llm/test_custom.py::TestCustom::test_custom_model` 在 MS-Swift `ff512877`、精确模型 revision `825c56c2ea1b022983c40221cda2b8189b0fdda4`、FP16、RTX 4090 和已发布源码 `1753e7c` 的公开 `torch_sdpa` profile 下完成全部适用 GPU 等级。A 组完整 GPU 节点从42增至43，剩余66降至65；CPU-only和硬件排除项不变。

- L1：Native239543.0复用；Candidate262933.0（qh07，单4090）原pytest setup/call/teardown通过，default/Jinja两请求保留512-token上限及原相等断言。324个真实checkpoint keys、324个FP16 CUDA参数和输入设备已核，fallback0。
- L2：复用262749.0与Native241087.0/241107.0/261037.0的原15-token prefill最后位置完整词表`[1,256000]`原件，数值逐字节一致，原atol=rtol=0.01未变。不扩展为完整生成轨迹。
- L3：原函数只有推理和回复断言，没有优化器、保存或恢复，按源码记不适用。
- L4：262933.0同一真实GPU UUID，两路径各2次预热及5次同步测量，default/Jinja耗时比分别2.239344938/2.245033817≤3，峰值比均0.999135975≤2，所有测量回复与Native相同。每个Candidate进程6份原编译JSON证实UNFUSE_FMA、无fast-math和实际profile。

源码已发布至[特性分支](https://github.com/King-Wood-Shen/jittor/tree/support-unit-a-bf16-linear-vendor-20261213)，[PR9](https://github.com/King-Wood-Shen/jittor/pull/9)仍为草稿，未合并核心main。验收仅覆盖上述配置。SourceCore/Structure/Smoke并非全绿：已保留旧结构失败、NativeCore严格CUDA与CPU代码边界及两个Smoke超时；auto-flush两个失败标记正独立取完整回溯。它们不被改写为通过，本记录也不认证整个源码树、默认安装或其他后端。

[逐等级记录及证据SHA](a-nemotron-scoped-gpu-accepted-20261214.json)。原失败和诊断历史仍保存在[算子记录](a-operator-localization-20261212.md)。
