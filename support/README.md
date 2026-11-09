# 支持记录

`scope.json` 是唯一范围，包含自动发现的 upstream_features 和本仓工具 cases；`upstream-catalog.json` 按模型/方法/Trainer/任务等轴枚举分母；`upstream-suites.json` 仅声明精选官方测试。`results.json` 仅记录实际本仓 host 结果与经过审查的 runtime_runs。`case.template.json` 是新增场景模板。

新增特殊 token 的 CUDA 功能验证保留在[独立运行证据](evidence/CUDA-23-new-special-tokens.md)。它覆盖一项公开 `swift sft` 配置及 checkpoint 新进程重载，不构成通用官方测试矩阵验收。
缓存数据集的公开导出及 SFT 单项 CUDA 配置见[实际运行记录](../docs/cached-dataset-runtime.md)。证据保留原始 `0a23` 安装身份，不替代或降低当前 `77236a` pin 的验收门槛。

模型生成数据采样的单卡本地 Transformers 适配记录见[任务验收索引](evidence/SAMPLER-SAMPLE-cuda-bounded-20261107.json)。该条目记录四行 JSONL 的有界执行结果；官方 vLLM/4卡/视觉/PRM 与远程数据配置仍未验收，CUDA 支持矩阵保持未验证。

支持升级需要两侧完整 Swift 源码文件哈希、配套版本、core/compat pin、真实硬件、零fallback、完整逐节点测试生命周期、独立Torch对照及审查的数值断言。每个要求节点还须有 `node_placement[node]`：真实device、正整数tensors_observed、single_process worker_scope以及外部原始驻留trace的64位trace_sha256。通用runner现由 `unit_evidence.py` 记录实际测试张量、原始JSONL及来源摘要；父探针、纯主机节点、未物化张量、观测错误和未完整观测的worker不能授予设备支持。Ascend门禁交叉核对生命周期、worker范围、NPU和物理驻留计数；设备端核验原始trace哈希，CI检查内嵌回执而不访问服务器私有路径。分布式场景仍须扩展逐worker验收协议。

字段：runtime_runs以run id索引；scope的test_nodes列出必需节点，runtime_evidence.<device>引用run id。候选oracle_run_id绑定独立oracle；comparison填写kind=official_assertions、reviewed_nodes、description、有限非负atol/rtol。支持partial/unsupported/not_applicable须填写limitations。新条目默认unverified；删除条目和已验收来源变化须显式复核。

用 `python tools/check_support.py` 和 `python tools/support_matrix.py` 检查；`--update` 生成唯一双语支持表。

<a id="validation-template"></a>

## 验证模板

`tasks.json` 保存审查过的中英文任务名称与人工优先顺序；范围和结果仍是唯一证据来源。`python tools/support_matrix.py --update` 同时生成支持页与验证页，CI 拒绝过期页或任务名称/锚点不一致。支持页仅保留单测一行及任务行，每个设备状态链接稳定验证章节。验证记录保留选择、结果、可读执行摘要和未覆盖配置。计划、失败和不适用理由不得隐藏；部分负面证据不能推导整个任务不支持。验收标准与复现说明放测试或验证页，支持页保持精简。

沿用 vLLM 模板：单测第一行，其余为官方示例任务目录。CLI 实现入口放教程导航；注册表和主机工具属于维护资料。支持页只保留导航和芯片状态表，每个状态链接到包含选定配置、结果、证据及未覆盖范围的固定验证章节。中英文任务名称只在 `tasks.json` 维护。

`tasks.json` 的键顺序是人工任务优先级的唯一来源：单测第一，其余依次为常用核心任务、扩展、规模化与专项场景。双语支持页与验证页保持同序。新增任务须明确安排位置，不按名称或验证状态排序。

训练支持表展示 NVIDIA / CUDA、AMD / ROCm 和 Ascend。CPU 测试及已有 CPU 证据保留在验证记录中。示例不要求先通过 CPU 验收：可直接在目标设备执行选定配置，与相同硬件上的独立原生参考对拍，保持数值、梯度及零 fallback 验收要求。

验证页仅为已登记 CPU 配置、结果或执行证据显示 CPU 行，不为每个任务添加空的 CPU 验收项。

任务按具体场景划分，例如 GRPO、LoRA 微调、DPO；`examples/train` 这类包含多个场景的父目录不能作为一项任务。模型、芯片和启动方式变体归入对应场景，每项选择代表配置验收即可。散落在父目录或芯片目录的脚本，按固定版本中的实际命令显式归类；新脚本未分类时检查失败。拆分已有条目时逐项复核证据，不把父项结论自动分配给子项。

独立算法若只有平铺脚本（如 CPO、KTO、MPO、ORPO、SimPO），每种算法各列一项并链接真实文件；不虚构目录，也不合并为父目录任务。有实际任务目录的场景仍按目录归组。

任务边界按具体场景维护；同场景的模型、芯片和启动配置合并。`tools/task_sources.py` 记录完整脚本归属，新脚本需先审查场景，再更新清单与双语名称。任务顺序以 `tasks.json` 为准：常用核心任务、扩展功能、规模化、专项与测速。

## 已测配置登记

`accepted-configurations.json` 保留已完成的代表配置及原始证据哈希，由 `results.json` 绑定文件摘要。生成器在原任务行显示“历史配置通过”或“已测配置通过”，在同一验证章节列出配置、证据索引和未覆盖范围。原始日志、数组、checkpoint 和权重保留在外部证据档案，不提交到仓库。

这些是原模型、精度及源码版本上的配置结论，不改变 `scope.json` 的当前运行时声明，也不替代当前 pin 的源码、设备、独立参考和数值门槛；单测汇总仍须单独验收。登记文件与生成页面须一起更新，禁止手工改表格或把原版本结论外推到新版本。

## 用户要求的测试验收

已有功能和历史配置成果保留，但不能代替新仓对应测试用例执行通过。逐项核验测试文件、nodeid、命令、源码/实际安装身份、设备、退出码及原始日志；证据审计完成前标为“新仓测试待核”，不计最终完成。

## 主分支状态展示（2026-11-08）

首页和正式支持表已接入 `ascend-direct-reuse.json`。Ascend 列逐项显示“直接复用；新仓测试待核”，Ollama 单列导出流程及加载待核；点击状态可查看原配置、源码版本、证据索引和未覆盖范围。复用安排与当前测试验收分别保留，不改变 `scope.json` 的设备声明。
