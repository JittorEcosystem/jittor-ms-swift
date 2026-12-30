# CUDA L1 · 318900.0

[tests/deploy/test_dataset.py::test_lmdeploy](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py#L40)

Jittor 2.0.2 与 LMDeploy 0.7.1 的 TurboMind 后端在 qh04 单张 RTX 4090 上完成原例。JUnit 通过 1 项，失败、错误及跳过均为 0。Slurm 退出码 0:0，耗时 00:08:57，采样峰值 22373 MiB。1,000 次生成请求均返回 HTTP 200，每条响应都有候选，其中 558 条首个候选的文本为空或缺失。原生回执未记录空文本数。两端提示词元均为 154,531 个，原生生成 28,589 个，候选生成 27,841 个。

沿用[原生 311470.0 的配置和输入核对记录](lmdeploy-dataset-inputs-311470.json)，KV 缓存比例为 0.5，未缩减调优范围。父进程前后与服务子进程启动时的回退计数均为 0。未测子进程退出计数。此记录仅覆盖功能执行，未验证运行时权重及逐词元分数。

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_dataset.py `f163a546b336949f9147c82961a6289124ea1a8e357339eb9f3028ed9d2a82bc`
- child `7969f7b8fd1923169fed80c7706bc9193072e2f14a1bc03b6254bcd21ff68b0a`
- receipt.json `31695db08186352248ad134ec5a4fc95c8b6d84dec896fbf47fd66bc5487ef7d`
- official.xml `794e558e998c3b009186e81fea7bfd32e9d5538f63cf4e9d437cfb07fb58a4f1`
- raw.log `7ae8c6a59f4958a934b79b1a601a20d84f5806100240e10f9548998c3a35d467`
- samples.csv `259597d50d9cd049996290cda663aa96efab003a8a36a1c26b2a8f18dc339b66`
