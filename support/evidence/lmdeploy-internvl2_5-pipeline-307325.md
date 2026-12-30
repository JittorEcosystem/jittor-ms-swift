# InternVL2.5-4B · LMDeploy pipeline · CUDA L2

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · `ff512877` · [L1 / Swift L2](g-astra2-internvl25-4b-20261219.md) · [JSON](lmdeploy-internvl2_5-pipeline-307325.json)

| 运行环境 | Step | 节点 | 设备 | 用时 | 退出码 |
|---|---|---|---|---|---|
| PyTorch 2.5.1+cu124 | 307085.0 | cscg-qh10 | 1 × RTX 4090 | 00:00:46 | 0:0 |
| Jittor 2.0.2 | 307325.0 | cscg-qh04 | 1 × RTX 4090 | 00:01:06 | 0:0 |

两端调用原始 `_infer_image_pipeline`，沿用原提示、cat.png 和 64 个生成词元上限。两端回复分别与归档的 Swift 结果（287279.0 / 287340.0）完全一致。L1 沿用原 pytest 记录。

327 组 TurboMind 权重、视觉特征、输入和生成词元编号以及 63 × 151,674 个分数均逐值一致。候选端后端回退次数为零。该配置完成全部适用验收。原例没有训练或性能断言，本次结果不涵盖管线速度或默认安装。

首次候选 307086.0 与归档 Swift 候选 287340.0 的 36 个 QKV 偏置均多出一个前导单例维度。隔离的 LMDeploy 0.7.1 加载器在 merge_qkv_v2 的一维分支显式赋值 `qkv = qkv.reshape(-1)`。修复后的候选与两份原生记录完全一致，含全部 36 个 BF16 偏置的形状 [2560]。其余条目与旧候选完全一致。346 个视觉与投影参数均一致。首次形状不符的记录保留。
