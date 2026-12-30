# DeepSeek-VL 1.3B · LMDeploy pipeline · CUDA L2

`tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · `ff512877` · [L1 / Swift L2](g-astra2-deepseek-vl-20261218.md) · [JSON](lmdeploy-deepseek_vl-pipeline-307332.json)

| 运行环境 | Step | 节点 | 设备 | 用时 | 退出码 |
|---|---|---|---|---|---|
| PyTorch 2.5.1+cu124 | 307001.0 | cscg-qh04 | 1 × RTX 4090 | 00:00:43 | 0:0 |
| Jittor 2.0.2 | 307332.0 | cscg-qh04 | 1 × RTX 4090 | 00:01:39 | 0:0 |

两端调用原始 `_infer_image_pipeline`，沿用原提示、cat.png 和 64 个生成词元上限。两端回复分别与归档的 Swift 结果（283262.0 / 283669.0）完全一致。L1 沿用原 pytest 记录。

171 组 TurboMind 权重、视觉特征、输入和生成词元编号以及 65 × 102,400 个分数均逐值一致。候选端后端回退次数为零。该配置完成全部适用验收。原例没有训练或性能断言，本次结果不涵盖管线速度或默认安装。

候选端 307023.0 在编译 FlashAttention 时超时。沿用计算节点的头文件和核心库，离线编译剩余对象后，候选端 307332.0 复用原生 307001.0，99 秒完成。采集的 310 项视觉与对齐模块状态、图像像素、投影特征和视觉输出均完全一致。该用时包含初始化，不代表推理延迟。
