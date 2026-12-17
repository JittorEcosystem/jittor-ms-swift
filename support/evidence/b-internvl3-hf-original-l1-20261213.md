# InternVL3-HF 原例文本一致性 CUDA L1

固定 MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，只覆盖 `tests/test_align/test_template/test_vision.py::test_internvl3_hf` 与原模型 `OpenGVLab/InternVL3-1B-hf`。`262271.2` 实际使用 1 张 RTX 4090，原 pytest 为 1 passed、0 failure/error/skip，JUnit suite 243.261 秒。原图片、提问、函数／helper、BF16、配置、128-token 上限和原断言保持不变；耗时只作记录，不是 L4。

**本次 L1 仅证明候选 SDK 与 HF 两条路径的解码文本相等，二者都是空字符串。** SDK 日志输出 EOS token `[151645]`；HF 空字符串由未改动的相等断言通过推得，未单独采集 HF 原始生成 IDs。Native `248972.0` 为非空回复，因此本次不声称候选与 Native 相等、回答质量通过或数值 L2。`test_internvl3_5_hf` 是另一个已登记节点，不在此重复计数。

**Job 和 Step 的 FAILED／exit1 状态保留。** pytest 完成后，私有 runner 读取 `_DeviceProps.uuid` 时抛出 `AttributeError`，未写成原 runtime receipt。原 runner 第 82 行复核官方文件字节，第 84 行断言前后 core SHA 一致且 fallback0；第 85 行的实际 traceback 证明这些前置语句已完成。这是明确的控制流证明，不能冒充已写出的 raw runtime JSON。FA2 总命中次数没有完整记录，本页不填写次数。

实际加载的 733 个 CUDA BF16 参数逐项与原 checkpoint 核对原值，完整 FP32 值 SHA256 两端同为 `42ce1f714cae4d3327bfdd0a02423d876ec12a907e0dab974eedcdc861dbf7a7`。该检查只证明加载权重，不替代推理输出数值。候选 Transformers 5.13.0、私有源码 tree `dc1870a50a69fe6df7e55cf8f96c2f7135e41aeb`，真实核心 SHA256 `746f2f652326253c162ed010d5f4ca70d84a54a403cc80c95eeb6ad74c7fbdd5`；本批不发布核心源码，也没有可安装 core commit。

本批仅增加这一个官方 L1，L2/L3/L4、完整节点与默认安装计数保持不变。旧失败和这次后置采集失败都保留；完整归档为 20 个条目、30,935,794 字节，主执行方已完成全量两次 SHA256 读取，独立复核另验签本地 15 份原件；Mac 未镜像全部大归档。原件、JUnit、权重值核验与独立覆盖复核按 SHA256 仓外归档。见[结构化证据](b-internvl3-hf-original-l1-20261213.json)。
