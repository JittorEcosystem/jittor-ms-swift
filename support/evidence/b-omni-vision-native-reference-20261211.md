# B 组 Omni 图片原例的 Native 参考

[中文](b-omni-vision-native-reference-20261211.md) · [English](b-omni-vision-native-reference-20261211.en.md)

固定 MS-Swift `ff512877` 的 `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni` 已在真正 PyTorch 上完整通过。当前只登记 Native 参考；Jittor 候选原例与独立 L2 仍未完成，各等级和完整节点计数不增加。

## 配置与执行

- 上游：[原始文件](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)，源码 SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`。
- 精确模型：`Qwen/Qwen2.5-Omni-7B`，revision `966424e71a6ef4669fbba56d958f0ed23a5d17ab`。五分片完整 SHA 复用已验签证明并核对文件身份，13 份运行文件重新验 SHA；无资产替换或上卡下载。
- Native PyTorch `2.13.0+cu130`、Transformers `4.56.2`；禁止导入 Jittor。原构造参数不变，`enable_audio_output=True`，保留 thinker、talker 和 token2wav；后者保持原 FP32。
- Slurm **256447.0**，qh10，实际 **1 张 RTX 4090**，Job/Step 均 COMPLETED `0:0`。JUnit：**1 passed、0 skipped、0 failed、0 errors**。

全部参数实测在逻辑 `cuda:0`：thinker 为 1,346 个 BF16 参数（17,863,627,776 B），talker 为 293 个 BF16 参数（2,702,720,512 B），token2wav 为 808 个 FP32 参数（1,796,205,056 B）。checkpoint 另有一个 32 元素 FP32 RoPE buffer，不混入参数数量。

## 原断言与输出覆盖

原函数、助手、seed42、`max_tokens=128`、temperature0 和 repetition_penalty1 均保留。默认模板与 jinja 模板各完整执行问候及原 cat 图片请求，保留两份四条消息历史和四次原始 INPUT_IDS 日志；最终图片回答完全相同，各 35 字，原 `assert response == response2` 通过。图片 URL 通过本地代理返回精确原始文件（SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`）。fixture 仅恢复原 main 导入及 Slurm 设备可见性、解析本地精确资产，并作构造后只读元数据核对；未插入前向 hook 或改变数学。

作业总耗时 46 秒，PyTorch 峰值 allocated **22,686,735,360 B**、reserved **22,972,203,008 B**。这些数值用于后续排程，原例没有性能门槛，不计 L4。一次运行的峰值不保证候选或其他配置的显存需求。

[机器回执](b-omni-vision-native-reference-20261211.json)保留精确 node、Step、卡数、设备、参数分组和仓外原始证据的 SHA-256。16 份原始归档文件均已验 SHA；原始日志、JUnit、缓存和模型留在仓外。候选 CUDA、独立数值对齐和默认安装尚未认证。
