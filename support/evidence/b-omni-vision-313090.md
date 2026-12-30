# Qwen2.5-Omni-7B · CUDA L2 · 313090.0

[`tests/test_align/test_template/test_vision.py::test_qwen2_5_omni`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L112) · [L1](b-omni-vision-original-l1-20261212.md) · [JSON](b-omni-vision-313090.json) · [Jittor](https://github.com/JittorEcosystem/jittor-ms-swift/tree/13661119a7eaded838e13ab7f6dfe95b74271bfa/tools/unit_cuda_mac2/omni)

复用原生 PyTorch 258540.1（qh10），候选 Jittor 313090.0（qh06）用时 11 分 24 秒。每个步骤各用一张 RTX 4090，退出码均为 0:0。两份 JUnit 各通过一项，无跳过。候选回退为零。旧作业 258540 的候选对照曾失败，本次只读取独立原生步骤。保留 258356.4 的 L1，按官方节点计一次完整验收。原例没有训练或性能断言，L3、L4 不适用。

两端使用模型 966424e7、Transformers 4.56.2 和原图，保留音频输出模块及全部权重。默认模板和 Jinja 各做一次文本及图文问答，原回复相等断言通过。输入长度依次为 20、771、20、771，贪心生成长度为 9、25、9、25。2,447 个参数和 275 个缓冲区的类型、形状和值逐项相同。四组实际输入和生成词元一致。每步比较 152,064 个分数，共 10,340,352 个，绝对和相对容差均为 0.01，最大绝对差为 0。四份数组逐字节相同。

独立候选配置使用融合 RMSNorm、预编译 FlashAttention 和按模型配置离线计算的非持久缓冲区。312962.0 在 meta 参数精度转换处失败，修复后转换保留 meta 设备。312985.0 的图像位置索引跨设备，随后将两处位置函数的范围张量放在词嵌入所在设备。这些修复仅在独立配置验证，未验证默认安装。
