# InternVL2_5-1B-MPO 独立配置验收

`tests/test_align/test_template/test_video.py::test_internvl2_5_mpo` · [8f5eb88d2](https://github.com/King-Wood-Shen/jittor/commit/8f5eb88d2c51c84e08aeb154c9071403cadaa96b) · [JSON](f-astra3-internvl25-mpo-video-profile-20261219.json)

原生 253557.0 与 Jittor 278951.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 3,182 MiB，回退 0 次。

原生 253557.0 使用 pytest 导入适配，ff512877 的全部 26 个函数语法树一致。Jittor 直接使用原始测试文件，637 个参数逐值匹配检查点。两端核验了相同的 15 个运行文件和视频，生成的 71 个词元逐个相同。278686.0 在第 60 个词元提前结束。278775.0 和 278873.0 将首次偏差定位到首个视觉块第二次 MLP 投影，允许 BF16 归约后 281,228 项偏差消失。复测使用 cuDNN 9.19，关闭视觉 FlashAttention，语言层使用 eager。回退起始值由进程结束时累计次数为零推得。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
