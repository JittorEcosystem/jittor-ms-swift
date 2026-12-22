# MiniCPM-V 4.6 · 限定配置同卡 CUDA L4

`tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · MS-Swift `ff512877`

PyTorch 2.13.0+cu130 `291439.0` · Jittor `291439.1` · cscg-qh04 · 1 × RTX 4090 · Transformers 5.7.0

原生与候选都通过官方断言。每轮复制请求并设种子 42，推理前后同步 CUDA。每套模板预热两次后测量五次，取耗时中位数和框架报告的最大分配峰值。双端共 28 次回答均与 L2 对照一致。候选复用一个无可见 GPU 的 TorchVision 进程。计时包括每次图像传输与缩放，计时后逐一核对全部 28 份缩放输出，均与原一次性进程的输出逐字节一致。

| 模板 | 原生秒 | 候选秒 | 耗时比 | 原生字节 | 候选字节 | 峰值比 |
|---|---:|---:|---:|---:|---:|---:|
| swift | 3.773659 | 8.628018 | 2.286380 | 2746619904 | 2737868800 | 0.996814 |
| jinja | 3.598397 | 8.591262 | 2.387525 | 2746619904 | 2737868800 | 0.996814 |

两个模板的耗时比和峰值比分别满足 3 倍和 2 倍上限。候选后端零回退，扩展摘要未变。仅适用于 L2 记录的单图请求与隔离配置，不涵盖默认安装或冷启动。

[L2](f-astra2-minicpmv46-l2-20261223.md) · [JSON](f-astra2-minicpmv46-l4-20261223.json) · [CUDA replay](https://github.com/JittorEcosystem/jittor-ms-swift/tree/e4ee5fc16fce4ee6e415d1b14c2068799bbbdd6d/support/replay/astra2_minicpmv46)
