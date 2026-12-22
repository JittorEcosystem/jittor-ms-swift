# MiniCPM-V 4.6 单图数值复现

[English](README.en.md) · [限定配置 L2 证据](../../evidence/f-astra2-minicpmv46-l2-20261223.md)

本目录保存 291034.0 中的 11 个数值函数，函数语法树已逐一对照原始脚本。额外的导入检查只允许 Transformers 5.7.0、Jittor Torch 兼容层及一个可见 CUDA 设备。提取后的模块做过静态核对，设备证据来自提取前的完整脚本。

在已配置的独立推理进程中，将本目录加入模块搜索路径。在构造官方引擎后、首次推理前调用一次。

```python
from reduction_replay import configure

configure(engine.model)
```

仅用于已记录的 BF16 配置、231 个输入位置和单词元解码。函数会在当前模型实例上替换部分前向计算，结束进程即可解除。代码保留分块长度、张量形状和无梯度检查。不要用优化模式关闭断言。

该模块只包含语言模型的归约和递推适配。权重、图像、视觉预处理桥接、编译扩展和运行环境须单独准备。它不会修改已安装的 Transformers 或默认 Jittor 行为。
