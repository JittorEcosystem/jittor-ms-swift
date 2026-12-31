# CUDA L1 · 306982.0

[tests/deploy/test_dataset.py::test_vllm](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py#L36)

在 cscg-qh04 单张 RTX 4090 上通过官方原例，Slurm 退出码为 0:0。JUnit 通过 1 项，耗时 1177.660 秒，无失败或跳过。1000 次生成请求均返回 HTTP 200，客户端逐条确认非空 choices。

仅限 Jittor 2.0.2 和 vLLM 0.29.0 的私有 eager 配置。[适配记录](https://github.com/JittorEcosystem/jittor-ms-swift/commit/0123e02584de6a71ee4810568775a65210d09428)说明子进程如何加载私有副本。VLLM_USE_FLASHINFER_SAMPLER=0 选择内置采样器。外层看门狗为 1200 秒。官方输入、请求参数及测试源码未改。工作进程的 7,615,616,512 个参数均为 cuda:0 上的 Jittor 张量，首次执行取证时回退为零，父进程测试前后回退计数均为零。

仅登记接口功能。InferRequest 接收 dataset 路由信息，未将此字段发给服务端。保留 306713.0 外层超时记录。可选 DeepGEMM 导入报告缺少 libtorch.so。服务子进程在收尾时退出码为 -15。未确认默认编译模式、数值对齐、性能或文本质量。

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_dataset.py f163a546b336949f9147c82961a6289124ea1a8e357339eb9f3028ed9d2a82bc
- official.xml f0ff5be8dd6f71b37da724a7524805e1b7562729632bc7f5757e236917008b8b
- receipt.json e7ca102743bfc9ce4a76c57fbd905cadb60637d17ea08fcf7d1e76620377adf5
- worker-2701567.json 64542a14323ce755b01286097c2bf42b6bfd016419f0eeb919b2490eaab5469b
- candidate.log a2dcadca638985291946cf60e623025e14aff324c2306b2628cccb6474371386
- step a6a55d524b259b92332bce1f1f6545d035607ffd0794a5fc75df1210179a8e42
- devices.csv 973b7e3fc5dd3db570b771577fe8a90819da788c5c82753d8018474c5efdf230
- archive-status.txt f60bb3f342a44a713f8e39e7d5b88a76fd1ef0efbdbe95f207f337ed52f2d992

### 与原生 306505.0 对照

[Swift InferStats 汇总](dataset-usage-306982.json)覆盖两端各 1,000 个完成请求。原生记录 2 个统计窗口，Jittor 记录 30 个。两端的提示词元总数都是 154,531，生成词元总数分别是 29,937 和 29,098，相差 839。总数相同不能证明逐条输入相同。

两端的请求参数均为 seed 42、temperature 0.8、max_tokens 256。原生使用 FLASH_ATTN 和 FlashInfer 采样，Jittor 使用 TRITON_ATTN 并关闭 FlashInfer 采样。两端均设置 result_path=None，未保存逐条回复。现有证据不足以确定差异源头或评价回答质量。

## 批量部署原例验收

[双端回执](dataset-vllm-pairs-324807.json)对应原客户端打印的回复数量。两端各有 1000 条 HTTP 200 响应，每条均有非空 choices。候选端在 GPU 工作进程每次执行模型前检查回退即报错策略和回退计数，未另采集退出计数。原例在所列 eager 配置下通过批量部署验收。原例未规定文本准确率、训练或速度门槛，不计数值 L2。
