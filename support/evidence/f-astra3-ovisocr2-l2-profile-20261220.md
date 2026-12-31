# OvisOCR2 · L2

`tests/test_align/test_template/test_vision.py::test_ovis_ocr2`

原生 280243.0 和 Jittor 280810.0 各使用一张 RTX 4090，两种可见性设置在各自步内均只返回分配卡的 UUID。两端均通过原始全文断言，10 个模型文件、图像和 933 个输入词元一致。24 个预填充语言层输出和 226 步 logits 的形状、类型和 SHA-256 均相同。绝对与相对容差保持 0.01。累计回退终值为零，由单调性推得初值为零。

保留 280211.0 视觉配置的超差记录。仅在 OvisOCR2 推理配置中对齐 RMS 归一化、卷积、门控递归计算和注意力分块。280780.0 和 280796.0 预填充已对齐，第 12 步仍错一个坐标数字。280792.0 即时读取干扰了候选结果。280804.0 延迟读取复现两端输出，第 7 层递归输出仅一项不同。280807.0 的四线程束归约顺序与原生 12 组求和完全一致，缓存快照取自更新后。280809.0 在真实缓存解码中验证 24 层全部一致。独立配置不改变固定基线和已有 L1 计数。

`CUDA 13, BF16, JITTOR_OVISOCR2_LANGUAGE=1, JITTOR_OVISOCR2_CUDA_LINSPACE=1, JITTOR_GOT_OCR_WELFORD=1, JITTOR_FLASH_ATTN_JITTOR=1, JITTOR_FLASH_ATTN_DIRECT_PACKED=1`

[ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [2d17831e2](https://github.com/King-Wood-Shen/jittor/commit/2d17831e2c0929b88297926e83b6c683bde31ea4) · [JSON](f-astra3-ovisocr2-l2-profile-20261220.json) · [L1](f-astra3-ovisocr2-profile-20261220.md)

## CUDA v2 限定配置复核

仅验收上述配置的官方单测。原生 280243.0 在 qh04、候选 280810.0 在 qh13，各用一张 RTX 4090。两端启动脚本均在 pytest 前用 Git 比对了 ff512877 原测试文件，保留模型类型、模板类型、关闭思考模式和全文四条断言。历史 Swift 工作树为 5562a754，不能据此宣称默认安装通过。

[输入及解码对照](ovisocr2-template-inputs-20261230.json)覆盖工作树与固定版的四个差异文件。两处 InternVL 注册与 OvisOCR2 无关。模型名没有末尾斜杠或三连下划线，路径归一化保持原值。图片使用 Qwen3_5Template 的 v3 路径，不触发 v2.5 视频元数据或 v2 位置删除条件。固定版两端离线复核了输入，均从历史记录还原 480 字符的原文，并在第 226 个词元首次停止。

[独立加载对照](ocr-load-315536.json) 315538.0 和 315538.1 核对了 473 个参数和 3 个缓冲区。[历史 CUDA 数值](ocr-archive.json)每端共 79,049,728 个值，均有限且一致。L1 和 L2 仅计一次。原例无需训练或恢复，无性能目标或声明，L3 与 L4 不适用。
