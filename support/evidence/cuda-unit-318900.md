# CUDA L1 · 318900.0

[tests/deploy/test_dataset.py::test_lmdeploy](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py#L40)

Jittor 2.0.2 与 LMDeploy 0.7.1 的 TurboMind 后端在 qh04 单张 RTX 4090 上完成原例。JUnit 通过 1 项，失败、错误及跳过均为 0。Slurm 退出码 0:0，耗时 00:08:57，采样峰值 22373 MiB。1,000 次生成请求均返回 HTTP 200，每条响应都有候选，其中 558 条首个候选的文本为空或缺失。原生回执未记录空文本数。两端提示词元均为 154,531 个，原生生成 28,589 个，候选生成 27,841 个。

沿用[原生 311470.0 的配置和输入核对记录](lmdeploy-dataset-inputs-311470.json)，KV 缓存比例为 0.5，未缩减调优范围。父进程前后与服务子进程启动时的回退计数均为 0。未测子进程退出计数。此记录仅覆盖功能执行，未验证运行时权重及逐词元分数。

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

离线复核采用两端的 `ChatCompletionRequest.parse()` 和 `template.encode(request, True)`。两端重建的 1,000 条提示都以数据集中已有的完整助手回复结尾，最后一个词元均非 EOS。提示共 154,531 个词元，摘要与[先前的输入核对](lmdeploy-dataset-inputs-311470.json)一致。这里模型接着已有回复生成。用首条请求的模板单独解码一个 EOS，两端都得到空字符串。原始回执缺少逐条生成 ID，无法据此判断 558 条空文本的实际结束原因。

SHA-256

- test_dataset.py `f163a546b336949f9147c82961a6289124ea1a8e357339eb9f3028ed9d2a82bc`
- child `7969f7b8fd1923169fed80c7706bc9193072e2f14a1bc03b6254bcd21ff68b0a`
- receipt.json `31695db08186352248ad134ec5a4fc95c8b6d84dec896fbf47fd66bc5487ef7d`
- official.xml `794e558e998c3b009186e81fea7bfd32e9d5538f63cf4e9d437cfb07fb58a4f1`
- raw.log `7ae8c6a59f4958a934b79b1a601a20d84f5806100240e10f9548998c3a35d467`
- samples.csv `259597d50d9cd049996290cda663aa96efab003a8a36a1c26b2a8f18dc339b66`
- native offline log `c76851c6782da6c4b4709ce5a392834ea0d0839cba18b33c9ec73d945cd960bb`
- candidate offline log `51b47a7a85332c7f3a1a3a26fb87c9a2b0af924881517f9388de18c494b221ee`
