# MiniCPM-V 4.6 图像描述 · 限定配置 CUDA L2

原生 281061.0（PyTorch 2.13.0+cu130，JUnit 19.350 秒）与候选 291034.0（Jittor，JUnit 41.367 秒）各在 qh04 使用一张 RTX 4090，均通过原始断言，无失败、错误或跳过。两端使用 Transformers 5.7.0 和同一组 8 个模型文件、同一张 COCO 图片及原始提示。

Swift 和 Jinja 各有 231 个输入位置。跨端输入 ID、预处理结果、回答和全部 128 个生成词元一致。每个模板比较 128 × 248,094 个有限分数，两套模板合计 63,512,064 个，全部逐值相同。最大绝对差为零，绝对和相对容差均为 0.01。

单行解码的 RMSNorm 宽度为 1024。290707.0 和 290708.0 在第 11 步复现相同输入和权重，输出仅索引 530 不同。候选改用 256 线程按四个元素一组累加，再执行块内归约。290826.0 的前 11 步与原生 290677.0 一致，随后用完整官方测试确认两套模板。

候选沿用隔离的 FP32 卷积、分块扫描、门控归一化和解码递推归约。分块调用 36 次，注意力命中 3,322 次，后端回退为零。结论仅覆盖本次图像请求和隔离配置，不覆盖默认安装。

`tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [JSON](f-astra2-minicpmv46-l2-20261223.json) · [L1](f-astra2-minicpmv46-image-20261219.md)

## 同卡性能测量

PyTorch 2.13.0+cu130 `291215.0` · Jittor `291215.1` · cscg-qh04 · Transformers 5.7.0

原生和候选使用同一张 RTX 4090，均通过官方断言。每轮复制请求并设种子 42，推理前后同步 CUDA。每套模板预热两次后测量五次，取耗时中位数和框架报告的最大分配峰值。双端共 28 次回答均与 L2 对照一致。

| 模板 | 原生秒 | 候选秒 | 耗时比 | 原生字节 | 候选字节 | 峰值比 |
|---|---:|---:|---:|---:|---:|---:|
| swift | 3.969704 | 14.252552 | 3.590331 | 2746619904 | 2737868800 | 0.996814 |
| jinja | 3.670310 | 14.463304 | 3.940622 | 2746619904 | 2737868800 | 0.996814 |

候选设置 `CUDA_LAUNCH_BLOCKING=1`，后端零回退，扩展摘要未变。两套模板的峰值比均在 2 倍以内，耗时比均超过 3 倍上限。本次测量未通过 L4。

[JSON](f-astra2-minicpmv46-timing-291215.json) · [CUDA replay](https://github.com/JittorEcosystem/jittor-ms-swift/tree/119a00f1bc75d199d7ca86d7ac2df15d6858d4ca/support/replay/astra2_minicpmv46)

复用缩放进程后，同卡 L4 已通过。[同卡 L4 实测](f-astra2-minicpmv46-l4-20261223.md)
