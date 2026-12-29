# Qwen-VL-Chat · Jittor CUDA L1

[tests/test_align/test_template/test_vision.py::test_qwen_vl](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

2026-12-24，299802.0 在 qh04 单张 RTX 4090 执行原始两轮 pytest。JUnit 记录 1 项通过，耗时 698.924 秒，无错误、失败或跳过。pytest 返回 0，853 个参数张量均为 Jittor Var，后端回退始终为 0。原始测试源前后摘要一致。

**299802.0 的 Slurm 退出码为 1:0。** pytest 结束后，外层采集器检查图片列表时失败。原钩子监听 Session.get，模型使用 requests.get，未在该钩子留下图片记录。原始第二轮 303 个输入 ID 中包含原图 URL。

2026-12-28，独立补证 313979.0 在 qh04 单张 RTX 4090 退出 0:0。只调用官方第二轮推理函数，复用首轮原回复及原猫图，未重跑首轮或 pytest。首个前向的 303 个输入 ID 全部吻合，KV 初始为空。853 个参数张量均为 Jittor CUDA Var。视觉编码器返回一个形状为 [1, 256, 4096] 的 BF16 张量，设备为 cuda:0，后端回退为 0。

两次第二轮均回复 “What is the purpose of the Python programming language?”，与图像无关。原例只调用推理，没有答案正确性断言。仅登记功能 L1，保留两次执行各自的退出状态。未验收语义、数值或性能。

原生 295410.0 在 qh04 单张 RTX 4090 上运行，PyTorch 2.11.0+cu130、Transformers 4.48.3，JUnit 通过且 Slurm 退出 0:0。旧采集 295031.0 和 295348.0 均退出 1:0，保留各自记录。

[两轮词元对照](qwen-vl-turns-295410.json)显示，295410.0 与 299802.0 的首轮 20 个输入 ID、8 个生成 ID 及回复均相同。第二轮 303 个输入 ID 仍相同，首个生成 ID 已分叉，原生为 43288，Jittor 为 3838。两端分别生成 35 和 11 个 ID，均含结束符 151645。原生与补证 313979.0 使用同一张原图。输入 ID 和图像文件相同仍不能证明视觉嵌入或模型加载状态一致。

Qwen/Qwen-VL-Chat · SHA-256

- test_vision.py dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0
- cat.png c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da
- visual (FP32 bytes) ad60d3d8863395fa52603586187edbbcb15fb0773dfb5b92b5b5f559597e2d16
- model.sha256 e2785a423fb8583ab9821668c0327e0c6369d9f5d7aff92ecefbe4adbeab1751
- 299802.0/raw.log 8c031b1dffb7d5727df56b2c49f7e20159c5c57134b22f079285a744c42a31c4
- 299802.0/receipt.json 475f46636a31823137260e6758c9c7fd7252906c29b9b73970f8305b5d26da3b
- 299802.0/device 300c14a2a7c2170c63948b722fb14f1473b52618a61d3bd9c47f9d64120d0d0a
- 299802.0/step 447a963ac8c873c027036f28b5ab40f39e1c1a0caf3568fb28d0ddaf79befcd4
- 299802.0/cgroup ed0cacf8ab076337856c69f6fce645b4b27633fb75749ea7ab54fa24ce358dc9
- 299802.0/junit.xml ff5466c913734aae00793400f3519c37b7c1043b99eef3f756bcb4d251cf9759
- 313979.0/raw.log 73fcbae5fccb7c42a538eca1d0088a26edefdb9038a9da6ac63bff5f3cd1f45c
- 313979.0/receipt.json 8b9b05fcfd57f6cfe3b7a33427a05ef98010840ac9ddb3bb8c74c570eef489e7
- 313979.0/device f1d663b973b1ac8722deaea83b5906428ee3ea90323ce67d22dcc547b1f59ccb
- 313979.0/step fd0f3261397f1dd4add6d693badd3904ae73b6c7fc7c21f2b15c9bcf6f8ceda9
- 313979.0/cgroup b0b12ddfb422e763d6c11d61f5eb910927b958977ca07894d7d2e961612f9731
