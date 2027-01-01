# Llama 3.2 Vision 11B · CUDA L1

[tests/test_align/test_template/test_vision.py::test_llama_vision](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L323)

[双端记录](llama-vision-327488.json)中，PyTorch 327454.0 和 Jittor 327488.0 各用一张 RTX 4090，各通过一个官方用例。两端均用 Transformers 4.51.3、LLM-Research/Llama-3.2-11B-Vision-Instruct 的同一组 17 个文件和原始猫图。10,670,220,835 个参数均以 BF16 放在单卡上。

运行器把可见设备限定在 Slurm 分配范围内，从本地解析模型和原图，并提供上游函数需要的推理与日志对象。候选使用 Jittor 2.0.2、独立兼容层和 FX pytree 接口，运行前后回退计数均为零。原测试源码和断言保持不变。

两端各用 Swift 和 Jinja 进行两轮对话。每端的两套模板给出相同问候，跨端问候措辞略有差异，原生 35 字，候选 34 字。四次图像回复均为“这是一只小猫。”，满足原例对两套模板第二轮回复相等的要求。仅验收该配置的模板功能。未返回生成词元 ID，未评估数值对齐或性能。
