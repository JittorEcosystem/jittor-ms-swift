# D 组 Qwen2：原官方完整 100 请求 GPU 推理

[中文](d-plain-full100-original-cuda-20261209.md) · [English](d-plain-full100-original-cuda-20261209.en.md)

固定 [MS-Swift ff512877 原函数](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer.py) `tests/infer/test_infer.py::test_infer`，复用原生完整100请求 `247363.0`；候选 `251668.3` 完成原函数，JUnit 1 passed、无失败/跳过。原测试与断言未改，100请求、max_batch_size=16、BF16、未设置max_tokens均保留。

候选位于qh04/s1，实配1张RTX4090、8CPU96GiB；物理GPU索引1、逻辑cuda:0。339个BF16参数与实际logits均在CUDA，329次前向、fallback0。实际100条回复全部物化且非空，累计2400提示token、4700生成token；100条回复为同一段合理英文身份介绍，直接回应原问题。原生只打印前两条，未声称全部100条跨框架文本逐字相同。原函数没有独立数值参考或等式断言，独立数值L2未测且不计通过；无训练/恢复，L3不适用；无明确性能要求或性能声明，L4不适用，不新增样本矩阵。

Qwen2-7B-Instruct固定版本 `39693e977abe9d530648468641ad032a02ba93f7`，四分片15,231,271,872字节在作业独占临时盘完整验签。候选沿用核心 `38696f73a830918593b75053b4a59aa160a46508` 加已记录InternLM2选择器补丁（diff SHA-256 `6fdf2238fe0fa862e9fd7d61fbab21f5f36d724873b76e9dbfcc8baa3bf9c69e`）、Transformers4.48.3及原standalone backend fixture，不能外推默认依赖已通过。原测试SHA-256 `c807eb79b698df8fdffc4f600205d4d0fc00c946729b48fd4d33e981e5f1970d`。

Job31分38秒，计算Step16分11秒含冷编译；500ms进程树采样峰值15,264MiB是可能遗漏瞬态的下界，耗时和显存只用于排程。Job及计算Step均COMPLETED 0:0。[机器可读验收](d-plain-full100-original-cuda-20261209.json)保留原始文件哈希，完整私有验收回执SHA-256 `b6e57a0943dea469dc56549449a3625e32107d206f686843e863ad129cd3dbd1`。原始日志、模型设备观测及100回复仓外保留。

本批新增1个CUDA L1及1项完整原工作量去重记录；接续[此前logprobs两项](d-logprobs-original-cuda-20261209.md)，当前D组18个GPU标识中8项已覆盖、10项未完成，另5个CPU-only不补测。Reward的8,192块固定产物质量已过，仍不覆盖默认32,768块；整组未完成，官方跳过为0。

D SGLang original stream: native241827.0 / candidate251750.0; CUDA L1 +1, current D9/18GPU scopes covered,9remaining; no nonempty-content/numerical-parity claim. [Evidence](d-sglang-stream-original-cuda-20261209.md).
