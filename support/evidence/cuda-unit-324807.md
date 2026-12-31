# CUDA L1 · 324807.0

[tests/deploy/test_dataset.py::test_vllm_origin](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py#L48)

官方测试直接启动 vLLM 服务。cscg-qh04 单张 RTX 4090 上的 Slurm Step 324807.0 退出码为 0:0。JUnit 通过 1 项，耗时 2640.422 秒，无失败或跳过。1000 次生成请求全部返回 HTTP 200，每条均有非空 choices 和非空首选文本。612 条正常停止，388 条达到长度上限。

仅覆盖 Jittor 2.0.2 和 vLLM 0.29.0 的[私有 eager 配置](https://github.com/JittorEcosystem/jittor-ms-swift/commit/0123e02584de6a71ee4810568775a65210d09428)。InferRequest 接收 dataset 路由字段，发送前省略。VLLM_USE_FLASHINFER_SAMPLER=0。保留 306698.0 在 810 秒内只完成 121 条的记录。本次将 pytest 外层超时延至 2700 秒，官方源码、输入和请求参数不变。父进程测试前后回退计数均为零。工作进程首次取证时，7,615,616,512 个参数均为 cuda:0 上的 Jittor 张量，回退计数为零。

可选 DeepGEMM 导入缺少 libtorch.so。应用关闭完成后，资源跟踪器报告一个信号量待清理。原生 306504.0 已完成 1000 条，未保存逐条文本对照。仅登记 CUDA L1，未确认工作进程退出时的回退计数、逐条质量、数值对齐、默认编译模式或性能。

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_dataset.py f163a546b336949f9147c82961a6289124ea1a8e357339eb9f3028ed9d2a82bc
- official.xml a763ead1e45bcbd35e146c98ca89641d5c47f3a1a99677239dbc1e07100eaac6
- receipt.json c443b230c81ebcf5de3583d8ed68c168087a159190582ca3bfcda78fd570cf1d
- response-summary.json d64685e1085e0cb8475ec0b7c698e50a8b3f187c37cb87e5861e9cf8e9b7c62d
- worker-1219138.json e5664ab96f355938c3dfece2bad0680589bcc3862ef294aee3fae2f30c9287c6
- candidate.log b51d51dcdf915c0d6e22dd5393b950ffbf1e578846801f556eefede5251190aa
- step 3a30f1da64e36b25942fa5fbd94a794c20f826c409efe151b2681951d2392faf
- devices.csv 973b7e3fc5dd3db570b771577fe8a90819da788c5c82753d8018474c5efdf230
- archive-status.txt 0a5248d6594eff4b2c9f8c945686f6aa290f34eaa828c7bb9b0ab11f83b5a993

## 批量部署原例验收

[双端回执](dataset-vllm-pairs-324807.json)对应原客户端打印的回复数量。两端各有 1000 条 HTTP 200 响应，每条均有非空 choices。候选端在 GPU 工作进程每次执行模型前检查回退即报错策略和回退计数，未另采集退出计数。原例在所列 eager 配置下通过批量部署验收。原例未规定文本准确率、训练或速度门槛，不计数值 L2。

原生 306504.0 在最后一条回复和服务关停请求之后记录 EngineDeadError，随后应用完成关停。
