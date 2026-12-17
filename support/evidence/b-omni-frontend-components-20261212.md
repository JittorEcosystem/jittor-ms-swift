# B 组 Omni 前端组件与原例边界

固定上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，节点 `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni`。

元数据修复已随[源码 PR4](https://github.com/King-Wood-Shen/jittor/pull/4) 合入 `cuda` 的 `40ad8315dde493af7385a08aa1aa74ce246f99fa`，十个文件均回读验签。它发布现有 Jittor torchvision facade 的发行元数据，版本与 facade 一致，不借用原生发行版身份，不修改 Transformers 的可用性检测或模型数学。

Python 3.11 的相关文件系统结构检查 24 项通过；wheel、sdist、从 wheel 解包后的真实部署、清单及布局检查通过。`256664.0` 在一张 RTX 4090 上验证 C617 与实际 CUDA/cuBLAS，fallback=0。`256664.1` 成功构造真实 `Qwen2_5OmniProcessor` 和默认 `Qwen2VLImageProcessorFast`，原 cat 图片得到 `[2916,1176]` 与 `[1,54,54]` 网格。预处理张量设备未记录，不授予独立 CUDA 数值通过。

原例加载完全部五个权重分片，并将保留的全部模块参数物化到 CUDA0 后，严格 dtype 门禁失败：thinker 的五个参数共 6,914,560 元素为 FP32，独立 Native 同配置应为 BF16。其余 BF16 thinker 元素为 8,924,899,328；talker 和原 FP32 token2wav 保留。尚未推理，不是已证 OOM。JUnit 为 1 failed / 0 skipped；采样进程峰值 22,212 MiB 仅是加载阶段下界，不是 L4。

[Native 256447.0](b-omni-vision-native-reference-20261211.md) 直接复用；原配置、输入和断言不变。候选 L1、L2、完整节点与默认安装均未验收，所有通过计数不变。完整 42 文件归档已逐个 SHA256 核验，原始日志与大文件私有保留；结构化哈希见[证据 JSON](b-omni-frontend-components-20261212.json)。卷积构造 dtype 缺口独立修复和复测。
