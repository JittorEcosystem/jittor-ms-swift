# DeepSeek-VL 1.3B · LMDeploy · CUDA L4

`tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff512877/tests/test_align/test_lmdeploy_vlm.py) · [Jittor 3810d61f8](https://github.com/King-Wood-Shen/jittor/commit/3810d61f85e25ca19983022747ff68e6720ccbca) · [JSON](g-astra2-deepseek-vl-l4-20261221.json)

在 `286088.0` 中，宽度 1024 的 FP16 LayerNorm 连续调用回归通过，随后扩展编译超时。复用缓存的 `286146.0` 在第二次回复失配。`286301.0` 开启自动图重放时复现了第二次视觉输出差异，关闭后 16 次编码和投影均与原生一致。`286307.0` 的两次回复均匹配原生 298 字符。

`286315.0` 在 qh04 同一张 RTX 4090 上依次运行 PyTorch 2.5.1+cu124 和 Jittor 2.0.2。候选关闭自动图重放。两端各复用一个已加载引擎，串行调用官方 `_infer_image`，每次使用同一张 cat.png，计时前后执行 CUDA 同步。每端预热 2 次、实测 5 次。14 条回复均与原生对照一致，候选后端零回退。

原生与候选延迟中位数分别为 302.47 和 313.01 毫秒，延迟比 1.034846，限值 3。每 20 毫秒采集设备显存，覆盖各端进程全程，采样峰值分别为 20,532 和 21,078 MiB，比值 1.026593，限值 2。仅此配置通过性能阈值，候选稍慢且显存占用较高。

计算 Step 退出码为 0。父作业在后处理时误把显存 CSV 表头当作设备记录，退出码为 1。保留原文件并校验表头后，原生 1,631 条和候选 2,253 条采样的 UUID 全部一致。集群与本地离线复算摘要相同。
