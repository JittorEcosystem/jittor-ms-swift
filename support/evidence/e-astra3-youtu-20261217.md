# Youtu 单轮模板对照

`tests/test_align/test_template/test_llm.py::test_youtu_llm` 使用原模型和问题“你好”。原生 249096.0 与 Jittor 274115.0 各用一张 RTX 4090，均为 COMPLETED 0:0。两端各自通过默认模板与 Jinja 回复相等的原断言，JUnit 各 1 项通过。原生历史文件的导入位置不同，两个版本的测试函数与 `_infer_model` 语法树一致。

274046.0 在 Transformers 5.13.0 初始化 RoPE 时因 meta 设备转换失败。通过配置使用 Transformers 5.2.0 和私有 Jittor 环境。运行器补齐脚本入口导入，将原模型 ID 指向 14 个校验文件，并验证 `torch.types._dtype` 类型别名指向 `torch.dtype`。两种设备列表下只枚举到同一张卡，回退为零。仅计入该配置的 CUDA L1 功能和完整验收。原例不要求跨框架数值比较、训练或性能测试。见[回执摘要](e-astra3-youtu-20261217.json)。
