# 自定义 Nemotron 模型 CPU 验证

固定 Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 `examples/custom/model.py` 和 `examples/custom/model_hf.py` 均在登录节点 `cscg-qh00` 上用 0 张 GPU 通过。模型为官方 Nemotron-Mini-4B-Instruct，保留原提示词、`temperature=0`、`max_tokens=512` 和原脚本的 Swift/Jinja 输出相等断言。

两个入口分别在原生 PyTorch CPU 和 Jittor 2.0.2 CPU 通过各自的 Swift/Jinja 文本相等断言。Jittor 运行时的兼容层诊断计数为空，跨运行时的完整生成文本存在差异。

首次 Jittor 加载原始 PyTorch 权重失败，因为兼容层不支持 `torch.load(map_location='meta')`。复测在暂存快照增加 safetensors，转换后逐一核对 324 个张量的名称、形状、数据类型和数值。两个官方脚本均原样执行。`model.py` 的 Python 进程打印了通过标记，外层脚本在同次运行中被编辑，随后报 shell 语法错误。`model_hf.py` 使用修正后的外层脚本。

[机器可读回执](custom-nemotron-cpu.json)
