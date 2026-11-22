# 测试与验收

[English](testing.en.md) · [README](../README.md)

主机测试只验证静态来源、环境/证据拒绝规则、包边界与工具；不启动 JIT。官方测试入口是真实运行，需要已安装的固定 Swift 源码和完整依赖：

```bash
python tools/run_host_tests.py
python tools/upstream_inventory.py
python tools/check_support.py
python tools/support_matrix.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite sampler-contracts --output "$STATE/official-jittor.json"
# Run in the independent oracle environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite sampler-contracts --output "$STATE/official-torch.json"
```

可重复 `--node tests/<file>::<node>` 精选官方节点。保持官方测试原文；依赖缺失、收集错误、全 skip/xfail、backend 身份错误、源码差异或 fallback 均不算通过。执行器清理 pytest 环境注入并关闭自动插件加载，强制离线；有模型的官方测试须事先缓存资源。CPU/CUDA 执行入口不授予相应芯片支持；ROCm/Ascend 待专用执行器验收。

运行器核对实际 Swift 完整文件集合和配套版本，前后均检查；不能用同版本号、测试目录副本或 PyTorch 自己对自己冒充 Jittor。原始 JSON 用新外部文件保存，拒绝覆盖。

验收要求每个节点完整 setup/call/teardown 真实通过、独立 oracle、数值断言审查以及双方逐节点张量驻留 trace。通用官方 runner 提供父进程探针，验收协议提供逐节点 trace。详见[support 记录](../support/README.md)。

[主仓历史报告](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/results/2026-10-15-swift-trainer-installed-source.md)保留其 `606b602e…` 测量基线：tiny Llama FULL SFT 三步在 CPU/CUDA 的有界 L3，模型族 1/222、Trainer 1/13、task 1/5。历史 Swift 自带 LoRA 与本仓 Trainer `tuner_type=lora` 也不能混同。

本地 `tool-contracts` 场景只覆盖受控 fixture 与工具负向测试，作为维护记录保留。

**代表配置验收**：每项任务在运行前选择当前硬件可执行的代表脚本、模型/checkpoint、dtype、device、容差及目标验收等级，并与相同配置的独立原生 PyTorch 参考比较。指标任务可不涉及模型/checkpoint，但须声明具体指标、输入和状态。以选定配置为验收范围。其他配置保持未验证；部分验证记录已覆盖的配置。

## 固定训练协议（从主仓迁入）

完整数值协议由本仓 `tools/training/` 和 `tools/run_training_protocol.py` 维护；不依赖主仓测试目录，也不复制测速入口。`benchmark.py` 仍负责测速；本协议检查同权重、种子 0/7/19、完整请求梯度和三步参数轨迹。

```bash
# 在干净的本仓 checkout 中，使用 Python 3.11 与 C++ 工具链：
python tools/provision_training.py --state-root "$STATE/training" --run
# 已配置好独立环境时：
python tools/run_training_protocol.py --oracle-python "$ORACLE_PY" \
  --candidate-python "$SHIM_PY" --upstream "$UPSTREAM" --wheel "$WHEEL" \
  --device cpu --output "$STATE/evidence"
```

`support/training-protocol.json` 固定上游和 core/compat 源码。候选必须分别从固定 Git 提交安装 `jittor` 与 `jittor-compat`，不能用无法证明来源的 editable 安装。执行器拒绝相同解释器、旧输出目录、缺失依赖和来源不符；缓存按两侧隔离。CUDA 需另行配置真实工具链和设备；ROCm/Ascend 尚未接入该协议。每日 CPU workflow 执行完整协议，并在失败时保留外部日志；数值验收待完成。

离线汇总也会重新读取 candidate 环境中实际安装的 Jittor、jittor-compat 元数据和
RECORD，核对全部记录的文件哈希，并匹配集成固定的框架版本。请连同证据保留
candidate 环境；环境缺失、空回执或安装内容变化都会被拒绝，不能仅凭 JSON 声明验收。

## 验收标准

<a id="cuda-acceptance-v2"></a>

### CUDA 适配验收 v2

CUDA-ACCEPTANCE-V2-20261122 对既有适配另作四维判定：**功能流程**（真实设备、公开接口、有效产物、零未声明 fallback）、**数值与任务质量**（按原例适用的容差及质量指标）、**训练与恢复**（原例适用时的多步更新、状态和独立进程恢复）、**性能**（原例或用户要求性能，或宣称加速时核预热、同步、同规模基线速度与峰值内存）。每维单独记通过、部分、失败、阻塞、未测或有理由的不适用。性能未测不能宣称加速。

每项先按支持表固定链接确认官方脚本、实际启用分支、原模型/数据/后端、通过条件与可复用证据。功能通过要求真实设备和后端、公开入口完成、无影响功能的错误、有效产物及原任务语义和质量。评估保留原样本数、预测和指标；语言模型评估的两个官方后端各须完成 100 条并报告准确率。分类核代表标签，排序核预期顺序，Agent 核工具名、参数、调用时序与后续输出。遵守原脚本或用户给定的质量阈值；真实偏差先最小复现，没有相关要求时不另设逐 token 或张量对齐门槛。原官方配置因 OOM 未完成时记功能失败；缩小配置仅作为诊断或单独限定结果。

普通功能回归可从可靠的既有日志附记耗时、实际设备与峰值显存，并说明测量口径；无可靠数值则记未测，不为补记录重跑。只有原例、用户要求或对外宣称更快/更省内存时，才单独评估性能 L4：固定模型、精度、设备、输入长度、批量、并发与后端配置，与独立基线在预热和同步后比较延迟、吞吐和峰值显存，并按预定阈值判定。普通运行耗时不构成 L4 通过。已有同身份通过证据直接复用，只补真实缺口。

浮点输出、梯度、注意力中间量和跨框架 optimizer 轨迹不以逐位一致或浮点 SHA 相同为通用门槛；应先固定输入、映射、有效域、误差公式、样本与阈值，再核逐元素误差、局部异常和任务指标。token ID、标签、mask、形状、dtype、设备、冻结参数、协议语义、必要顺序及应无损的同实现保存/重载仍严格检查。不得产生新的有效域 NaN/Inf。视觉框不要求坐标零误差，生成文本不要求逐字相同；量化质量不能只凭短文本或少量 token 判定。

旧官方测试的原断言结果、失败及日志继续保留；v2 判定另记，不改写成“上游原测试通过”。先离线复核同源码、模型、配置与设备的已有输出和 checkpoint，证据缺失时记部分并在补测前冻结预算。不得把替代模型或单个已测配置外推到固定链接的其他适用示例。

下表的 **testing L4 是同步性能验收**；既有适配回执中的“L4 工作流”属于另一命名空间，不能据此授予性能通过。

以固定上游入口、原仓测试和用户明确要求的配置为验收范围；下表只说明原例适用的检查方式，**不新增通用样本量或跨模型矩阵门槛，也不表示已经测得通过**。额外样本、留出集及专项质量预算仅在原仓或用户明确要求时执行；已有同源码同配置证据先复用。旧失败保留，额外扩展结果不阻塞原例结项。

| 任务 | 待复核的质量门槛 |
|---|---|
| 视觉定位 | 固定上游 `demo_grounding.py` 的正式输入仅为 `animal.png` 单图。核类别、目标数与一对一匹配；各匹配框 IoU ≥ 0.95，坐标绝对误差 ≤ max(2 像素，边长 0.2%)，并报告漏检、重复及无效响应。约 30 图扩展是可选研究，不是该官方示例的验收或结项门槛；既有扩展日志与旧失败保留。 |
| BERT GPTQ 量化导出 | 核固定官方配方的模型、校准输入、导出产物和原例推理断言；原仓或用户要求准确率预算时再按该预算比较。此前扩展的数百条样本及 1 个百分点预算不作通用结项门槛。 |
| 语言模型量化 | 核固定官方配方的配置、产物、重载及原例推理；原仓或用户要求 NLL/PPL 时再按该范围和预算比较。此前额外三方语料评测不作通用结项门槛。 |
| Agent 工具调用 | 按原例核工具名、必需参数、顺序和可解析结果；随机标识仅在契约允许时规范化。额外提示集、成功率及 logits/NLL 预算仅在原仓或用户明确要求时采用。 |

**未验证（待验收）**表示所需深度的证据待完成。主机测试只验证 fixture、适配逻辑和工具。有限验收覆盖记录中的节点及断言。

| 层次 | 所需证据 |
|---|---|
| L1：能运行 | 真实官方 API 无错误执行；仅导入成功不够，不声明数值一致。 |
| L2：数值对齐 | 独立原生 PyTorch 环境；上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype、device 一致。对比输出/logits/loss，以及所有相关输入梯度和参数梯度，包含 None/零/NaN/Inf 掩码。运行前声明各 dtype 的 atol/rtol，不要求逐位相同。 |
| L3：训练/状态对齐 | 多步 loss、参数和优化器状态轨迹；声明 checkpoint 能力时还需保存与恢复验收。 |
| L4：性能验收 | 同步执行，使用明确的真实规模，与独立基线比较速度及峰值内存，并声明验收阈值；仅输出耗时不算验收。 |

每个适用层次都要求节点实际张量位于声明的真实设备，并且零 fallback；记录每个 worker 和测试节点的真实设备。CPU、CUDA、ROCm、Ascend 分别验收，推理或不可微功能的 backward 可标不适用，但必须说明具体原因。

状态含义：**已验收**受链接证据范围限制；**部分**必须说明限制；**不支持**需有已知不兼容依据；**阻塞**表示记录中的前置条件或未解决失败，不是通过（解决前保留待验收并说明限制）；**不适用**必须说明原因。

训练支持表展示 NVIDIA / CUDA、AMD / ROCm 和 Ascend。CPU 测试及已有 CPU 证据保留在验证记录中。示例不要求先通过 CPU 验收：可直接在目标设备执行选定配置，与相同硬件上的独立原生参考对拍，保持数值、梯度及零 fallback 验收要求。

验证页仅为已登记 CPU 配置、结果或执行证据显示 CPU 行，不为每个任务添加空的 CPU 验收项。
