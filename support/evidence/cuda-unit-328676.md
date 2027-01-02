# Step3-VL-10B · CUDA L1

[tests/test_align/test_template/test_vision.py::test_step3_vl](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L1223)

[双端记录](step3-vl-328676.json)中的 PyTorch 328375.0 和 Jittor 328676.0 各用一张 RTX 4090。两端均使用 Transformers 4.57.6、相同的 21 个模型文件和原始海滩图片。运行器保留 Slurm 的可见设备，离线解析模型和图片，注入官方函数依赖的推理与日志对象。测试函数、生成参数和断言不变。

候选使用 Jittor 2.0.2、抗锯齿缩放和 47 份独立的非持久旋转位置缓存。旧候选 328422.0 在第 31 个词元分歧。隔离加载器对 47 层各两个 LayerScale.gamma 保留文件中的 BF16，避免按 FP32 占位参数升精度。加载后两端全部 10,171,750,144 个参数均为 BF16，候选回退为零。

Swift 和 Jinja 四次输入均为相同的 1182 个词元。温度 0，重复惩罚 1，均达到 128 词元上限。四份文本完全一致，描述了海滩上人与狗击掌的场景。仅验收原例的模板一致性。候选两模板首步分数相同，跨端首步最大绝对差 0.25，128 步贪心选择均一致。未验收 L2 或性能。该推理例不涉及反向、训练或恢复。
