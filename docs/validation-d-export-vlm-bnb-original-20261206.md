# D 组官方 Qwen2-VL bnb 导出验证边界

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，原节点 [`tests/export/test_quant.py::test_vlm_bnb_quant`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。[支持证据](../support/evidence/d-export-vlm-bnb-original-20261206.md)保留相同范围。

| 验收项 | 当前证据 |
|---|---|
| 官方 CUDA 原节点功能 L1 | 固定 Qwen2-VL-7B-Instruct 五片权重，bnb NF4 四位导出；Job 243388、数字 Step 243388.0 在 cscg-qh06/s2 使用单张 RTX 4090，`pytest` 1 通过、0 失败、0 跳过，Slurm 退出码 0 |
| 产物 | 原例保存两片量化 safetensors，连同配置等文件共 6,914,852,428 字节 |
| 显存观察 | 500 毫秒间隔的进程树采样峰值为 8,424 MiB；短暂峰值可能遗漏，不用作精确峰值或性能通过 |
| 独立 Jittor 侧与质量 L2 | 未验收；本原节点只调用 bnb 导出，源码中的 `infer_main` 已注释 |
| 训练或恢复 L3 | 原节点没有训练或恢复断言，不适用 |
| 同步性能 L4 | 未验收；本记录不宣称更快或更省显存 |

首次 Job 243384.0 在模型量化前因私有环境缺少 `qwen_vl_utils` 元数据失败；补入 `qwen-vl-utils 0.0.14` 和 PyAV 12.3.0 后，原测试源码与断言未改，复测通过。模型固定为 `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`，五片总计 16,582,831,200 字节，下载时逐片核 SHA256。原始 Slurm 日志、设备记录、输出与接受记录留在仓外；接受记录 SHA256 为 `ab1cfa2835c2b9db3ad21984b1d30c1194fbc7533f8e899b0811778f158a2d7a`。
