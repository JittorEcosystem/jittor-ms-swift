# OvisOCR2 · CUDA

`tests/test_align/test_template/test_vision.py::test_ovis_ocr2`

269277.0 和 280211.0 各使用一张 RTX 4090，原模型类型、模板和全文断言均通过。已核验相同原图及 933 个输入 ID。候选两次设备检查只看到同一张卡，累计回退终值为零，由单调性推得初值为零。沿用已有 L1 计数。

独立配置在加载后恢复视觉旋转编码缓冲区，对齐坐标计算和归一化归约顺序，tanh GELU 中间值按 FP32 计算后转回 BF16。280090.0 的非打包路径在分组查询解码时报错。280121.0 复现该错误，打包路径的单词元输出与原生完全一致。

首块注意力 22 个检查点和视觉 7 个阶段的形状、类型、FP32 数值哈希均相同。首步最高分词元同为 19479。248,320 个 logits 中有 113,212 项超过原绝对和相对容差 0.01，最大绝对差 0.15625。只采集了首步 logits，全模型 L2 未通过。

`CUDA 13, BF16, cuDNN 9.19, JITTOR_OVISOCR2_CUDA_LINSPACE=1, JITTOR_GOT_OCR_WELFORD=1, JITTOR_FLASH_ATTN_DIRECT_PACKED=1, JITTOR_FLASH_ATTN_HEAD_DIMS=64,256`

[a8924104d](https://github.com/King-Wood-Shen/jittor/commit/a8924104d45e9177ca49243f94ea5fb9b3664bde) · [JSON](f-astra3-ovisocr2-profile-20261220.json) · [L1](d-ovisocr2-original-cuda-20261213.md)
