# OvisOCR2 官方原例 CUDA 验收

`tests/test_align/test_template/test_vision.py::test_ovis_ocr2` 在记录的 D 私有运行配置中通过原官方 L1 功能验收。候选 **261076.0**，qh04，1张 RTX4090；独立 Native **255065.0** 的已过阶段直接复用。两端原 JUnit 均为1 passed、0失败/错误/跳过，候选 Job/Step 均 COMPLETED、0:0。

保留 MS-Swift4.5.2/ff512877、ATH-MaaS/OvisOCR2 revision31d93d3981cc93eca8b1ccd05afead7a0ffd122d、原 PNG、BF16、完整提示和 max_tokens4096。实际933输入token逐项与Native一致；三个model/template/is_thinking断言及原480字符全文OCR断言均通过。全部473参数位于cuda:0且为BF16，fallback0，峰值分配1,861,766,144字节。实际GPU UUID为GPU-3c43713b-3ee9-956f-d6cd-95e55d2cdfea。

复用此前已验收的D核心及CPU图像缩放支路，本项没有新增核心改动。图片响应仅以同SHA原图替代网络下载，模型数学全部在Jittor CUDA执行。原用例及helper的AST与ff512877一致；本次仅更新官方原例L1记录，不改变已有完整节点计数。原D25项及GOT记录保留。

首步诊断的故意中止不计官方通过；其原JUnit与完整原例分目录留存。预处理像素一致，首token19479一致；Conv3d、视觉块和logits存在数值差异，未获得整模型数值L2。原例无训练或明确L4要求，不授L3/L4，也不认证默认安装。约29分钟分配耗时包含冷编译及证据缓存归档，仅用于调度。

[机器可读证据](d-ovisocr2-original-cuda-20261213.json) · [SHA清单与可审计入口](../replay/D-ovisocr2-original-20261213/manifest.json) · [无GPU验收脚本](../replay/D-ovisocr2-original-20261213/audit_original_acceptance.py)
