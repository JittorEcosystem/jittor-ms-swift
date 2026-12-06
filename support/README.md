# 支持记录维护约定

`tasks.json` 定义官方任务名称与顺序；`public-task-summary.json` 是公开双语表的唯一展示登记源，只收录可公开的设备状态、已核实的去重配置数、模型家族、精度和固定旧版证据链接。内部运行证据留在仓外，不复制到公开登记源。上游任务与测试源码按 `upstream/lock.json` 的 Swift 固定版本链接。

先更新登记源，再运行 `python tools/check_support.py`、`python tools/support_matrix.py --update` 和 `python tools/support_matrix.py`。最后运行公开内容扫描及主机测试。不要手改生成页。表格设备格只显示限定状态与覆盖数，点击进入同任务的验证节；单测覆盖数是选定官方节点，示例覆盖数是可核实的不同配置。未核实的数量不显示。

模型生成数据采样的单卡本地 Transformers 适配记录见[任务验收索引](evidence/SAMPLER-SAMPLE-cuda-bounded-20261107.json)。该条目记录四行 JSONL 的有界执行结果；官方 vLLM/4卡/视觉/PRM 与远程数据配置仍未验收，CUDA 支持矩阵保持未验证。

支持升级需要两侧完整 Swift 源码文件哈希、配套版本、core/compat pin、真实硬件、零fallback、完整逐节点测试生命周期、独立Torch对照及审查的数值断言。每个要求节点还须有 `node_placement[node]`：真实device、正整数tensors_observed、single_process worker_scope以及外部原始驻留trace的64位trace_sha256。通用runner现由 `unit_evidence.py` 记录实际测试张量、原始JSONL及来源摘要；父探针、纯主机节点、未物化张量、观测错误和未完整观测的worker不能授予设备支持。Ascend门禁交叉核对生命周期、worker范围、NPU和物理驻留计数；设备端核验原始trace哈希，CI检查内嵌回执而不访问服务器私有路径。分布式场景仍须扩展逐worker验收协议。

字段：runtime_runs以run id索引；scope的test_nodes列出必需节点，runtime_evidence.<device>引用run id。候选oracle_run_id绑定独立oracle；comparison填写kind=official_assertions、reviewed_nodes、description、有限非负atol/rtol。支持partial/unsupported/not_applicable须填写limitations。新条目默认unverified；删除条目和已验收来源变化须显式复核。

用 `python tools/check_support.py` 和 `python tools/support_matrix.py` 检查；`--update` 生成唯一双语支持表。

单测第一节仅统计上游 Swift 官方 `tests` 用例。参数化节点按收集结果计数；L1–L4 有交集，不能相加。CPU/主机行为另列。示例适配、工具合约和设备探针不计入单测。尚无公开原始证据时标“待公开”，上游源码链接只作索引。历史通过不代表当前固定版本通过；失败及未覆盖范围留在对应验证节和固定旧版公开记录。

<a id="validation-template"></a>

## 既有公开记录索引

- [Qwen2.5 自我认知默认安装 CUDA 记录](evidence/self-cognition-qwen25-default-cuda.md)
- [Qwen2.5 自我认知候选版 CUDA 记录](evidence/self-cognition-qwen25-candidate-cuda.md)
- [新增特殊 token 的 SFT 限定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/support/evidence/CUDA-23-new-special-tokens.md)
- [缓存数据集限定记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/cached-dataset-runtime.md)
- [模型生成数据采样限定索引](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/support/evidence/SAMPLER-SAMPLE-cuda-bounded-20261107.json)
- [旧版已发布详细验证记录](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md)

## 当前固定版本 D 组主机原例

- [推理流错误控制流：两个原官方 CPU 节点](evidence/d-infer-stream-error-host-20261204.md)。仅覆盖冻结原断言的主机行为；其他 D 组节点与 CUDA 等级另行验收。
- [两条 D 组原官方 CPU 节点的验证边界](../docs/validation-d-stream-error-host-20261204.md)。

## 当前固定版本 D 组 FP8 原例

- [FP8 导出原官方节点的独立 PyTorch 与 Jittor CUDA 单卡功能记录](evidence/d-export-fp8-native-20261205.md)。两侧原断言通过；多输入数值 L2 与同步性能 L4 未通过验收。
- [该原例的验证边界](../docs/validation-d-export-fp8-native-20261205.md)。

## 当前固定版本 D 组 reward GPTQ 原例

- [reward GPTQ 原官方节点的独立 PyTorch 与 Jittor CUDA 修复分支功能记录](evidence/d-export-reward-gptq-native-20261205.md)。两侧原断言通过；冻结 500 对质量 L2 未达预算，同步性能 L4 未通过验收。
- [该原例的验证边界](../docs/validation-d-export-reward-gptq-native-20261205.md)。

## 当前固定版本 D 组 BERT GPTQ 原例

- [BERT GPTQ 原官方节点的独立 PyTorch 与 Jittor CUDA 功能通过记录](evidence/d-export-bert-gptq-original-20261205.md)。数值 L2 和同步性能 L4 仍待独立验收。
- [该原例的验证边界](../docs/validation-d-export-bert-gptq-original-20261205.md)。

## 当前固定版本 D 组 SGLang 独立基线

- [SGLang engine 与交互 infer 两条原官方节点的独立 PyTorch 单卡记录](evidence/d-sglang-engine-infer-original-20261206.md)。原 stream 输入仅返回 EOS，Jittor CUDA 与适用等级另行验收。
- [两条原例的验证边界](../docs/validation-d-sglang-engine-infer-original-20261206.md)。
