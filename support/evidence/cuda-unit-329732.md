# mPLUG-Owl2.1 · CUDA L1

[tests/test_align/test_template/test_vision.py::test_mplug_owl2](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L405) · [JSON](owl21-329732.json)

原生 329591.0 和 Jittor 329732.0 各用一张 RTX 4090，分别通过同一个官方 pytest 节点。保留 Slurm 分配的设备可见性，离线加载原始权重与猫图。两端均先注册原模型配置，再将原始分词器与视觉处理器绑定。词表大小为 151851。检查点未保存的 12 个位置缓冲区由模型按正弦和余弦生成。

候选 329625.0 在设备迁移时向 CPU 视图写入 CUDA 结果，未进入生成。329713.0 复现后，修正了已注册缓冲区视图的迁移，保留参数身份、缓冲区别名和原存储。最终候选没有加载 libtorch，后端回退为零。

原例只调用一次图文推理。两端的输入词元及图像摘要一致，均生成 13 个词元，回答为 “This is a picture of a cute kitten with big eyes.”，正确识别了小猫。仅计 CUDA 功能通过。未验收 L2 或性能，训练、反向与恢复不适用。
