# CUDA L1 · 304709.0

tests/test_align/test_vllm_vlm.py::test_deepseek_vl_v2

原断言通过，单张 RTX 4090，Jittor 参数位于 CUDA，无回退。仅确认 L1。

Source ff5128777dd3dc5538f1a95fbcc29442c327d7d2

- junit.xml SHA256 37ee955fed947e49025b7334d52a9f2e558a8e7c514a918233a64084f6c34214
- receipt.json SHA256 b5905b8294b9145f1edb94cb4684015faa502576263c07cd7026e9ffa969fea7
- worker-evidence.json SHA256 bf1efc260a398155893c8de6588ebb46aa765316182764d7998440ee36d3c87c

## 原生对照 · 2026-12-30

318896.0，qh04 单张 RTX 4090，DeepSeek-VL2 Tiny，vLLM 0.29.0，Transformers 5.13.0。318832.0 在预热时误用候选端插值入口。改用原生 timm 插值后，原全文断言通过，回复与 304709.0 相同。退出时有引擎清理警告。 只登记原生功能结果，数值与性能待验证。

两端使用相同模型版本和图片。原生生成达到 64 个词元上限。回复一致尚不能证明逐词元分数相同。

- Model revision `66c54660eae7e90c9ba259bfdf92d07d6e3ce8aa`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- Native JUnit SHA256 `963be3fcc230d066dcf062d3bc39dc4e1bd2e868095f0069c216349825c47cd1`
- Native receipt SHA256 `0943be76b37790e005afcd438bfa88eace4774c070c86d60b1e4899466d37ca1`
- Native worker evidence SHA256 `9e06b6670819feed5c89189bf8433563b93ae0e44a5a5e98cb5de1290128e0c3`
- Native generation trace SHA256 `bd77df0de5880246f30c30f0eb942bd544cb8fc0b2aa9701cfc8460df9850b36`

## CUDA v2 限定配置

两端通过原英文全文断言。候选采用保持存储的张量别名处理序列化，保留 304622.0 失败。[双端回执](deepseek-vllm-pairs-318896.json)核实单卡设备、模型版本、同一原图和候选零回退。只计原用例一次，复用 L1。未计模型 L2、训练或性能。
