# OvisOCR2 · L2

`tests/test_align/test_template/test_vision.py::test_ovis_ocr2`

原生 280243.0 和 Jittor 280810.0 各使用一张 RTX 4090，两种可见性设置在各自步内均只返回分配卡的 UUID。两端均通过原始全文断言，10 个模型文件、图像和 933 个输入词元一致。24 个预填充语言层输出和 226 步 logits 的形状、类型和 SHA-256 均相同。绝对与相对容差保持 0.01。累计回退终值为零，由单调性推得初值为零。

保留 280211.0 视觉配置的超差记录。仅在 OvisOCR2 推理配置中对齐 RMS 归一化、卷积、门控递归计算和注意力分块。280780.0 和 280796.0 预填充已对齐，第 12 步仍错一个坐标数字。280792.0 即时读取干扰了候选结果。280804.0 延迟读取复现两端输出，第 7 层递归输出仅一项不同。280807.0 的四线程束归约顺序与原生 12 组求和完全一致，缓存快照取自更新后。280809.0 在真实缓存解码中验证 24 层全部一致。独立配置不改变固定基线和已有 L1 计数。

`CUDA 13, BF16, JITTOR_OVISOCR2_LANGUAGE=1, JITTOR_OVISOCR2_CUDA_LINSPACE=1, JITTOR_GOT_OCR_WELFORD=1, JITTOR_FLASH_ATTN_JITTOR=1, JITTOR_FLASH_ATTN_DIRECT_PACKED=1`

[ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [2d17831e2](https://github.com/King-Wood-Shen/jittor/commit/2d17831e2c0929b88297926e83b6c683bde31ea4) · [JSON](f-astra3-ovisocr2-l2-profile-20261220.json) · [L1](f-astra3-ovisocr2-profile-20261220.md)
