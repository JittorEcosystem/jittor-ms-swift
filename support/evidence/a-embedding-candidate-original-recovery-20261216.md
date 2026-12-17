# Embedding Jittor 原例运行时恢复记录

`tests/train/test_embedding.py::test_embedding` 的 Native267216.0 L1/L3 已通过并发布，继续复用，不重跑。

两次候选预检失败均保留：268858.0，qh09，1张RTX4090，FAILED1:0，首错为只读预检误用了缺少的 `torch.cuda.init()`；v2删除该调用，保留公开set_device与实际UUID核验。268911.0，qh13，1张RTX4090，FAILED1:0，完成源匹配Jittor与Flash构建，真实dense BF16 GQA反向调用 `at::sum_out` 时命中旧私有C9的未实现占位。两次均未进入官方pytest训练，不是原例数值失败，也不计通过。

正式cuda已存在形状、dtype、设备和连续性校验，FP32累加及保留out存储/别名的原生copy_into实现；本次复用固定公开提交9896a644，不复制仅重绑定输出的旧补丁，不改生产源码。干净A独占运行时与执行入口共冻结17,486文件。恢复原理是补齐真实GQA反向所需的ATen操作，不移除反向、不改模型、数据、测试或容差。

此快照269015.0正在qh17用1张RTX4090运行，UUID `GPU-03f24f7f-9514-c906-f455-97cd5021f68e`。仍须通过真实BF16 Flash前后向，再于同一分配执行原1745/17数据、batch4/累积4、437微步、110更新及22份checkpoint完整读回。GPU专属编译与checkpoint使用节点scratch；必要证据32MiB封顶。

两个失败归档的SHA和逐文件manifest已独立验证，见[机器可读记录](a-embedding-candidate-original-recovery-20261216.json)。当前没有新增官方通过；不授L2/L4、默认安装或整库支持，A组完整43/剩余65不变。
