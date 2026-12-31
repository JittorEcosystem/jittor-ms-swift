# gemma-3n-E2B-it · CUDA L1

`tests/test_align/test_template/test_vision.py::test_gemma3n` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [PR #5829](https://github.com/modelscope/ms-swift/pull/5829) · [Jittor](https://github.com/King-Wood-Shen/jittor/commit/af4d7044becbf377229ac93c92e1ba1a19779b0e) · [JSON](f-astra3-gemma3n-profile-20261220.json)

原生 282507.0 和 Jittor 282962.0 各使用一张 RTX 4090，均通过原始断言。两端使用 Transformers 4.56.1，核对快照 `0646804ed01fdd9880d5db59d489c6db418a0a35` 的 17 个文件及原图。Jittor 回退计数始末均为零。此配置仅计功能验收，固定基线不变。

原生 282507.0 使用 PyTorch 2.8.0+cu128、torchvision 0.23、Transformers 4.56.1 和 timm 1.0.19。与 281914.0 的五个模型输入逐位一致，首次记录到差异的是视觉塔第 0 块。生成第 8 步，词元 236764 和 16855 的分数由 20.5 和 20.25 变为相同的 20.375，选择 16855。该环境已在本次验证，未确认上游最初的依赖版本。282615.0 主机内存不足，随后将作业主存从 40 GiB 调至 72 GiB。282695.0 显示 GELU 未在构造时拒绝 inplace，修正构造签名后 timm 可按原逻辑调用。

282836.0 的语言层缺少 Normal.icdf，使用原生 erfinv 实现。282934.0 未采集逐层数值，在 clear 处生成 central，未通过原断言。282962.0 以同一修复版本加入只读前向钩子，记录选定层和 128 步分数，原始前 200 字符断言通过。第 26 步 clear 和 central 得分分别为 17.0849、17.0645。读回会引入同步，未确认两次输出差异的唯一原因。五项输入逐位相同，视觉块 0 数值和语言层精度仍与原生不同。本次仅验收带观测的功能配置。

## CUDA v2 复核

仅带只读钩子的候选配置满足原 200 字符前缀断言。续文不同，保留 282934.0 无钩子失败。两端均固定 ff512877，测试脚本运行前后摘要相同。每个 Step 的设备隔离探针在两种可见设备设置下均只见同一张 RTX 4090。[双端回执摘要](vision-version-pairs-20261231.json)覆盖原图、模型清单对应的回执与回复。仅计上述配置一次，保留旧失败，未计模型 L2、训练或性能。
