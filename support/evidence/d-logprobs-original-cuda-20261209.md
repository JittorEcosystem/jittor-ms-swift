# D 组 logprobs：两条原官方 GPU 函数

[中文](d-logprobs-original-cuda-20261209.md) · [English](d-logprobs-original-cuda-20261209.en.md)

固定 [MS-Swift ff512877 原测试](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_logprobs.py)。两条完整原函数在独立原生与 Jittor CUDA 侧均已通过；本批只补候选缺项，复用已核验原生原件。适用范围包含真实模型推理、原请求回复，以及返回 logprobs 字段的结构/有限性；不授予独立概率数值对齐或默认固定依赖通过。

| 原官方 node ID | 原生复用 | Jittor 正式 Step | 原体与返回字段结果 |
|---|---|---|---|
| `tests/infer/test_logprobs.py::test_infer` | `247332.0`，1 passed；2回复、367生成token | `251643.4` 内该用例1 passed；2回复、369生成token，369次CUDA前向 | 两个原问题均有非空对应回复；322和47个返回token条目，每项有2个top候选 |
| `tests/infer/test_logprobs.py::test_stream` | `247338.0`，1 passed；只消费首流、324生成token | 同一 `251643.4` 内该用例1 passed；只消费首流、320生成token，320次CUDA前向 | 320个返回token条目，每项有2个top候选；第二个协程未消费，原warning保留 |

候选Job/计算Step均COMPLETED 0:0，JUnit合计2 passed、1个原有未await警告。qh04/s1实配1张RTX4090、8CPU96GiB，物理GPU索引3，逻辑cuda:0。339个BF16参数、实际logits均位于CUDA，689次模型前向，fallback0。两函数按原模块fixture顺序共享同一模型，符合原standalone先非流式后流式的顺序，没有新增请求或缩减原生成上限。

保留原RequestConfig：temperature=0、logprobs=True、top_logprobs=2、max_tokens未设置，流式项另有stream=True。Qwen2-7B-Instruct固定版本 `39693e977abe9d530648468641ad032a02ba93f7`，四分片共15,231,271,872字节，在Job独占临时盘完整验签。源测试SHA-256 `325e97af184702af9c09867a5cb77c174f8ff2f3d7b47a86b8662ad706d2ee12`；原standalone设置fixture SHA-256 `f4f0d75a999b812f05d62eb5ba917b22ef344c43ebc77361630ba65abba09d7b`。原测试、输入与断言未改。

额外的只读观察保留原函数已经返回的概率字段，共689个token条目、2,067个标量，所有返回标量均有限；每个token有两个top候选，返回值范围[-19.25,0]。这证明字段被实际生成且结构有效，不能代替独立原生概率逐值对照。原生概率字段未采集；两侧文字和生成长度差异保留，不追加逐字、逐token或扩展样本矩阵。原函数没有数值参考/等式断言；按[原例范围规则](../../docs/testing.md#cuda-acceptance-v2)，独立数值L2记未测且不授予通过，原体功能范围不因此新增实验。L3不适用：无训练或状态恢复；L4不适用：无原例/用户性能要求或性能声明。

观察插件R2在pytest启动前更新，只记录返回字段并原样yield流式对象。版本标识与实际哈希 `ec861441d9c54296ac0cf54f7e11b0aa8f3443269aa9bac535fd06c5da430055` 已由运行身份及runtime事件回读；旧观察版本哈希、更新时原测试尚未启动的回执一并保存。没有改已提交SBATCH命令、原测试或数值算法，没有重跑GPU。候选使用核心 `38696f73a830918593b75053b4a59aa160a46508` 加已记录InternLM2选择器补丁、Transformers4.48.3及私有fixture；这些条件不能外推默认包。

总Job25分51秒、计算Step9分34秒含冷编译；500ms进程树采样峰值15,556MiB可能遗漏瞬态，仅用于排程。此前32-token容量探针不计原例通过，既有失败不改写。[机器可读验收](d-logprobs-original-cuda-20261209.json)列原始文件哈希，私有完整回执SHA-256 `73c5a21149820aa4fcd743d9ddd1824f9ab26c2a80a363f322b6ba750fe7c9ba`，JUnit SHA-256 `cd2789a17c2b60ae8160236305ab63c008dbfee77d0b63420cc14182053d843c`。原始日志与概率记录仓外保留。

本批新增2个CUDA L1及2个适用原体范围的去重完整记录。加上[此前五项完整原工作量范围及Reward边界](d-original-gpu-six-20261209.md)，D当前18个GPU标识中7项已覆盖、11项未完成。Reward8,192校准块质量通过仍不覆盖默认32,768块；CPU-only不新增GPU信用，整组未完成。

后续批次：完整100请求原例通过，当前D组GPU范围8/18已覆盖、10项未完成。[Evidence](d-plain-full100-original-cuda-20261209.md)
