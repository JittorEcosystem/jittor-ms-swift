# allenai/OLMoE-1B-7B-0924-Instruct 模板验收

`tests/test_align/test_template/test_llm.py::test_olmoe` 使用固定模型，校验 13 个文件。原生与候选均通过默认模板与 Jinja 第二轮回复完全相等的原断言。

原生 PyTorch 253859.0 在 cscg-qh04 上执行，采样峰值 13732 MiB。Jittor 274092.0 在 cscg-qh04 上执行，采样峰值 14550 MiB。每端仅分配一张 RTX 4090，JUnit 各通过一项，作业与步骤均为 COMPLETED 0:0。候选在两种设备可见设置下都只枚举到分配的卡，回退计数保持 0。

历史原生文件把导入和日志初始化移至模块级。已按历史 SHA256 核对源码，所有顶层测试及辅助函数语法树均与 ff512877 相同。本项仅覆盖原例功能，不增加独立数值、训练或性能计数。见[设备与文件摘要](e-astra2-olmoe-20261217.json)。
