# Qwen2-7B 的 LMDeploy 服务原例 · CUDA L1

固定 MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 `tests/deploy/test_logprobs.py::test_lmdeploy`，源文件 SHA256 `83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93`。两端使用 `Qwen/Qwen2-7B-Instruct`，revision `39693e977abe9d530648468641ad032a02ba93f7`，保留原请求、配置、模型和断言。LMDeploy 0.7.1 TurboMind 的 `TM_GEMM_TUNE=seq=512` 仅限定启动时的 GEMM 调优范围。

两端分别分配一张 RTX 4090，各 1 通过、0 失败、0 错误、0 跳过。原生 PyTorch 2.5.1+cu124、Transformers 4.48.3 在 qh06 Step `275353.0` 用时 24.265 秒，JUnit SHA256 `631b8fdaacdbfe937a64cf62bb26e72d862fd06491d9f8ffad980dc13861f912`。Jittor 2.0.2、Transformers 4.56.2 在 qh04 Step `275429.0` 用时 74.566 秒，JUnit SHA256 `c1c09549301ccd1fc01cf161b82745510065eb960aeb4789b66f8fe26bf050be`，运行回执 SHA256 `e5da51af836700be396bc9e41e21466db31096666ccb5aa03b4e22df29dc6743`。候选运行前后 532 份源码摘要一致，父进程回退计数前后为零，部署子进程启动时为零，未单独读取子进程退出计数。两端退出清理时均有信号量警告。

候选使用[独立 Jittor 提交](https://github.com/King-Wood-Shen/jittor/commit/abe87ad57de70a886478fa296aa977fed9624922) 的 DLPack 接口。Step `275394.0` 两端各 3 项 DLPack 检查通过，但原例在权重转换后崩溃。Step `275410.0` 定位到显卡型号识别时的 C++ 正则析构。通过配置仅在子进程导入原 `_turbomind` 扩展时使用 `RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND`，随后恢复加载标志。

两端的模型列表及两次 `123*234=?` 请求均返回 HTTP 200。普通、流式合计各 54 个输入和 42 个生成 token，均打印 logprobs。两端普通回复中的 28622 算术有误，原例未检查答案正确性。仅记录该配置的服务功能，不授予全词表数值、性能、整项或默认环境通过。

**实跑源码复核。** 私有配方和运行回执中的 `abe87ad57` 标识 DLPack 改动。实际构建归档另含 `ae4c71c1a` 和 `1514f4c1a` 的裁剪与算子注册改动。按 Git blob 逐文件核对，全部 3,475 个跟踪文件均与[实跑组合提交 a43b2fa77](https://github.com/King-Wood-Shen/jittor/commit/a43b2fa778116d73faf320bf04dcb5dce25c6756) 一致。该提交在运行后按源码归档复原，原回执保留。复用同一 Step，计数不变。

## 逐词元复核

复用 `275353.0` 和 `275429.0` 的普通回复及流式回复。按顺序拼接每次流式返回的 8 段 logprobs，四份结果均为 21 个词元（含结束标记）。文本、UTF-8 字节、所选词元的 logprob 和返回的候选列表全部一致。

原请求设置 `top_logprobs=5`，每个位置实际只返回所选词元，logprob 均为 0。此记录仅验证已返回的字段，无法验证五个候选的概率分布。四份输出均给出 28622，正确乘积为 28782。维持 L1。

四份词元序列的规范化 JSON（键排序、紧凑编码）SHA-256 均为 `3f8e51ff36434b0273382de30ab413603bc27b55af5dbb32a641155c7c6aef2e`。

## 生成分数补充对照

在 qh04 上，原生 Step `282778.0` 和 Jittor Step `282816.0` 各使用一张 RTX 4090，Slurm 步骤耗时分别为 35 秒和 541 秒，包含环境准备。两端复用原客户端和同一版本的模型。观察器复制 TurboMind 的生成配置，仅为副本启用 `output_logits='generation'`，未改请求、采样参数或断言。此对照未重跑官方 pytest。

普通和流式各输入 27 个词元，生成的 21 个词元 ID 在两端完全一致。每次记录 21 × 152064 个全词表分数，转为 FP32 后两种请求共比较 6386688 个值，最大绝对误差为 0，零位置一致。四个数组的 SHA-256 均为 `cce0a5030beea3aa6347f0b98cae3dced81315c9f23d2a0329f64f47b690520e`。候选父进程、子进程启动及两次采集的回退计数均为零。两端退出时均有信号量清理警告。

补充运行在 TurboMind 接口处记录到 `top_k=20`。原始 HTTP 返回只证明每个位置返回了一个候选，原例内部的实际 `top_k` 未直接记录。本次只确认固定请求的全词表分数一致，未认证加载参数或性能，官方等级仍为 L1。比较摘要 SHA-256 为 `c03e0a626e180f10ef5b7d515965fcb3f3f798d3a4bccfe02c604388f66b3025`。
