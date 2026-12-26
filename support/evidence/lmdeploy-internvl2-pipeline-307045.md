# InternVL2-2B · LMDeploy pipeline · CUDA L2

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · `ff512877` · [L1 / Swift L2](g-astra2-internvl2-20261218.md) · [JSON](lmdeploy-internvl2-pipeline-307045.json)

| 运行环境 | Step | 节点 | 设备 | 用时 | 退出码 |
|---|---|---|---|---|---|
| PyTorch 2.5.1+cu124 | 307018.0 | cscg-qh04 | 1 × RTX 4090 | 00:00:38 | 0:0 |
| Jittor 2.0.2 | 307045.0 | cscg-qh10 | 1 × RTX 4090 | 00:09:52 | 0:0 |

两端调用原始 `_infer_image_pipeline`，沿用原提示、cat.png 和 64 个生成词元上限。两端回复分别与归档的 Swift 结果（287278.0 / 287339.0）完全一致。L1 沿用原 pytest 记录。

171 组 TurboMind 权重、视觉特征、输入和生成词元编号以及 65 × 92,553 个分数均逐值一致。候选端后端回退次数为零。该配置完成全部适用验收。原例没有训练或性能断言，本次结果不涵盖管线速度或默认安装。
