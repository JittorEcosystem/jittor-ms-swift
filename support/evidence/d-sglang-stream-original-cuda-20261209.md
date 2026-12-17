# D 组 SGLang 原流式函数 CUDA 验收

[中文](d-sglang-stream-original-cuda-20261209.md) · [English](d-sglang-stream-original-cuda-20261209.en.md)

固定 [MS-Swift ff512877 原函数](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_sglang.py) `tests/infer/test_sglang.py::test_engine_stream` 在候选 Step `251750.0` 完成1 passed、2个依赖弃用警告，Job和计算Step均COMPLETED 0:0。独立原生 `241827.0` 已通过，本批直接复用。原 `alpaca-gpt4-data-zh#1` 完整会话（含gold assistant）、Qwen2.5-0.5B-Instruct、max_tokens=1024及原断言均保留。

候选qh04/s1实配1张RTX4090、8CPU96GiB，物理GPU5、逻辑cuda:0。实际模型worker使用Jittor torch shim；170个打包后的BF16参数全部在CUDA，一次实际模型前向返回CUDA float32 logits `[1,151936]`，该worker的fallback0。父进程预检与真实worker/模型设备证据分别保留。原生首token为EOS151645，无可见文本；候选原流同样未打印可见文本，但未捕获候选采样token/finish元数据，因此不声明候选EOS-ID相同或非空内容通过。按原断言规则验收原函数功能，不追加非空输出断言，也不授予独立内容质量或数值对齐信用。

复用[既有单卡SGLang适配入口](../../docs/cuda-evidence/sglang-demo-201406.md)的tensor-native attention、pytorch采样、串行调度及密集RMSNorm/RoPE实现，在Jittor/compat2.0.2私有site、SGLang0.4.6、Transformers4.51.1环境重验本条正式原例。默认context_length仍None，模型实际上下文32768、mem_fraction_static=0.88，KV池容量1,609,059token；没有缩减原上下文、KV比例或请求。精确模型988,097,824字节与原CSV在运行前重核SHA，哈希见[机器可读验收](d-sglang-stream-original-cuda-20261209.json)。这不是默认依赖通过，也不覆盖另外两条SGLang推理函数或原ARC-c评测。

总Step13分14秒含bootstrap冷编译，JUnit阶段5分38秒；500ms进程树采样峰21,714MiB可遗漏瞬态，仅作排程依据。L2独立模型输出数值对齐未测，原函数无数值参考断言，不扩充实验矩阵；无训练/恢复，L3不适用；无原例/用户性能阈值或性能声明，L4不适用。完整私有回执SHA-256 `18532e8b89d7299141ea7ef4e304ab068ea98e990d9f6af9d805ea7d6f36a4a8`，原始日志、worker设备与输入轨迹仓外保留。

本批新增1个CUDA L1及1个去重完整原体记录，接续[完整100请求批次](d-plain-full100-original-cuda-20261209.md)后，当前D组18个GPU标识中9项已覆盖、9项未完成；5个CPU-only不补测，官方跳过0。Reward8,192块质量记录仍不覆盖默认32,768块，整组尚未完成。

D SGLang pair: native241860.0/241859.0, candidate251808.0/.1; CUDA L1 +2, current D11/18GPU scopes covered,7remaining. [Evidence](d-sglang-pair-original-cuda-20261209.md).
