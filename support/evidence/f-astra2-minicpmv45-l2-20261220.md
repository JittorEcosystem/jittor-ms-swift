# MiniCPM-V 4.5 · 限定配置 CUDA L2

`tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

ModelScope `fdf79bdaada6f9ec177912b633d7a9d868305af2`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · 281056.0 | cscg-qh04 · 1 × RTX 4090 | 21.706 | `07531483e5d69af1aa7f251ca03e4532e2e6356d564942199edc2801edb6a885` |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/3a9468f077911662105efcc468757c28ba9aca9a) · 281347.0 | cscg-qh04 · 1 × RTX 4090 | 53.615 | `7efd6f3cb244a076c4a3429ccb0b9cd9c254843448a552ef0758b25d28cda954` |

两端核验同一组 24 个模型文件和同一张 COCO 图片。Swift 与 Jinja 各使用 220 个输入位置，生成 128 个词元。输入 ID、初始嵌入、生成 ID 及全部 38,847,488 个有限预测分数均跨端逐位一致。

281058.0 在依赖准备阶段退出。281059.0 通过官方断言，但第 10 个词元出现分歧。逐层对照将首差定位到重采样器注意力。首版分批投影通过合成回归，但 281269.0 在第 5 个词元分叉。真实输入对照显示，原生权重切片保留梯度标记时会展平转置后的行。修复后的 CUDA 路径检查原始参数，对这些输入展平计算并在 BF16 舍入后加偏置。281345.0 的键值投影和注意力输出均与原生逐位一致，双端新增回归通过。

原生 Transformers 4.56.2 与候选 4.51.3 运行同一固定版本测试。候选使用隔离的子类检查及链接提交中的 Jittor 模块。两份 FlashAttention 库和 17 份编译记录的哈希前后不变。注意力命中 9,216 次，无缺失，后端零回退。结论仅覆盖此配置的图像请求。

[JSON](f-astra2-minicpmv45-l2-20261220.json) · [L1](f-astra2-minicpmv45-image-20261219.md)

## 跨卡测量

`283887.0` 的原生测量完成后，候选 `283887.1` 超时。仅补测候选 `284307.0`，零回退。每个 Step 使用一张 RTX 4090，每套模板预热两次、同步测量五次。Swift、Jinja 的原生耗时中位数分别为 7.515、7.565 秒，候选为 8.516、8.513 秒。两次作业的物理卡不同，未通过同卡校验，不计入 L4。 [JSON](f-astra2-minicpmv45-separate-20261221.json)

[同卡 L4 实测](f-astra2-minicpmv45-l4-20261221.md)
