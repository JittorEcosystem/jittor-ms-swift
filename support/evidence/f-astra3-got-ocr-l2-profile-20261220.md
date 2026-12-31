# GOT-OCR HF · L2

`tests/test_align/test_template/test_vision.py::test_got_ocr_hf`

原生 279410.0 与 Jittor 280049.0 各使用一张 RTX 4090，核验相同的 8 个模型文件和原图，均通过原始前 200 字符断言。两种可见性设置在各自步内均只返回同一张卡的 UUID。累计回退终值为零，由单调性推得初值为零。原比较器核对 145 份数组的形状、类型和 SHA-256，全部逐位一致，含 12 个视觉层输出及 128 步 logits。绝对和相对容差仍为 0.01。

279738.0 视觉层一致，logits 超差。279762.0 探针语法错误后，279787.0 定位到颈部首次归一化有 77 项差异。279813.0 对 256 通道启用 Welford，仅在颈部和投影使用 channels-last，7 个检查点全等。279851.0 确认两处输出哈希一致，首步 logits 仍有 107,279 项超差。

279920.0 原生组件复现首步，候选直接加载遇到 meta 张量错误。279957.0 改用原引擎后精确复现候选。279967.0 缩小差异。280021.0 旋转后的查询和键一致，上下文从第 129 个位置开始有 3,816 项差异。关闭直接打包路径，恢复自动分块选择，280037.0 首步 63 个检查点全等。独立推理配置不改变固定基线和已有 L1 计数。

`Transformers 5.13.0, CUDA 13, BF16, JITTOR_GOT_OCR_WELFORD=1, JITTOR_GOT_OCR_SOFTMAX=1, JITTOR_FLASH_ATTN_JITTOR=1, JITTOR_FLASH_ATTN_DIRECT_PACKED=0`

[ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [bcc7828ff](https://github.com/King-Wood-Shen/jittor/commit/bcc7828ff8401036f6acbc7f6ff5e09319bf7c5f) · [JSON](f-astra3-got-ocr-l2-profile-20261220.json) · [L1](f-astra3-got-ocr-profile-20261218.md)

## CUDA v2 验收复核

两端原 pytest 各在 qh04 使用一张 RTX 4090。原始日志中的数据集路径指向同一份独立 Swift 副本，归档复核时该副本的 532 个 Swift 文件和测试文件均与 ff512877 一致。289 个输入 ID、128 个生成 ID 及 217 字回复一致。原例只断言前 200 字符。

[归档复核](ocr-archive.json)确认每端 74,150,400 个数值均有限且一致，其中包括 19,438,080 个分数。[加载对照](ocr-load-315536.json) 315536.0 和 315536.1 在 qh04 同一张 RTX 4090 上核对了 471 个参数和 2 个缓冲区，候选回退为零。仅上述配置计入 L1 和 L2，保留 275719.0 插值失败和 275834.0 投影差异。原例不涉及训练和恢复，无性能要求或性能声明，L3、L4 不适用。
