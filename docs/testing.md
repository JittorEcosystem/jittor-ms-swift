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

可重复 `--node tests/<file>::<node>` 精选官方节点；`--all-official-tests` 选择固定清单的全部111个测试文件，`--collect-only` 单独记录收集而不计执行。保持官方测试原文；依赖缺失、收集错误、全 skip/xfail、backend 身份错误、源码差异或 fallback 均不算通过。执行器清理 pytest 环境注入并关闭自动插件加载，设置常见离线环境变量；有模型的官方测试须事先缓存资源。CPU/CUDA/Ascend 执行入口均不自动授予芯片支持；ROCm 尚待独立执行器。逐文件记录收集与执行状态，没有 pytest 节点的脚本入口继续保留待执行。

运行器核对实际 Swift 完整文件集合和配套版本，前后均检查；不能用同版本号、测试目录副本或 PyTorch 自己对自己冒充 Jittor。原始 JSON 用新外部文件保存，拒绝覆盖。

默认官方单测配方接受 `pyproject.toml` 声明的固定 Core 和 compat 归档。运行器核对精确 URL、compat 子目录、[归档锁](../support/default-framework-archive.json)中的 SHA-256、实际导入文件的归属和安装 RECORD；审计器会从原安装重新核对身份。训练协议和本地源码配方仍要求真实 Git 安装的固定提交。归档校验只证明来源与安装身份，不授予数值或设备支持。

`runtime_context.runtime` 在框架启动前和全部正常/异常退出时记录 `recipe_versions_before/after` 与 `installation_identity_before/after`。范围包括原九项配方、Torch/NPU/core/compat、集成包及 ModelScope、MathVerify、HFHub、tokenizers 等指定依赖；缺失的可选包保留为 `None`。身份包含实际安装根目录、metadata 目录及 METADATA、RECORD、direct_url 等文件的安全摘要和文件绑定，不输出原始 direct_url。相同版本的文件替换、目录变化、依赖新增/消失或读取失败也会拒绝通过；无关宿主包导致的 site-packages 目录时间变化不算漂移。退出复核保留已收集报告、`pytest_exit_code` 和原始异常，另记守卫错误；即使 pytest 全部通过，安装身份变化仍产生失败回执。父进程要求每个声明成功的当前 worker 都有完整且自洽的安装身份守卫；完全缺少这些字段也不能通过。该检查不替代完整源码/RECORD 归属、数值和设备证据，也不能为被强制杀死而无法完成退出复核的进程补齐证据。

安装快照直接调用标准库 `MetadataPathFinder`，通过目录形式的 `PathDistribution` 读取真实文件，绕过第三方 metadata finder。compat shim 可以公开不同的 Torch 版本，而不替换物理安装的 Torch 分发。守卫保留实际 `sys.path` 优先级及全部匹配的物理候选，包括重复与被遮蔽的安装；任何已记录候选变化仍失败。前后搜索路径单独留痕，无匹配元数据的无关路径新增不虚构安装漂移。物理元数据缺失时，即使虚拟 finder 提供该包也仍记缺失。目录形式 dist-info/egg-info 保留既有完整文件、root、inode 和哈希核验；归档或虚拟元数据不能替代该身份。本改动只修正观察来源，不改变框架公开 metadata 语义。

candidate 保留框架启动前、bootstrap 边界和退出时的完整文件系统 raw 发现记录；可比较的 `installation_identity_*` 继续表示原始 installed scope。仅在固定框架来源和 RECORD 归属核验完成、原 pytest 收集开始之前，才可将唯一的 Core 生成 Torch 运行时投影单独记录。观察器将 active InstallContext、registry、原生 owner 与已加载且有源码归属的 activation reader 绑定；精确的 runtime/site 目录须位于原安装根之外。部署入口、METADATA、top_level 字节须等于这些特定 RECORD 所有的 Core 资源，其他 metadata 文件须缺失。该清单由观察器推导，不冒称 Core 生成 manifest，也不写入 Core 资源或发行元数据。

退出及成功回执校验再次核对 raw 投影和完整源码、复制文件、root、inode 绑定。bootstrap 期间真实安装变化、任一原始重复候选变化、未知同名路径、额外 RECORD、复制文件替换、源码或资源变化、清单篡改及 raw/来源证据缺失都会拒绝通过。Native 没有投影例外；bootstrap 缺少充分来源证明时不会过滤未知 metadata。此观察边界不改变公开 metadata 语义，也不授予设备或数值支持。

仅三个已核验的生成副本及两个 metadata 镜像在稳定身份比较中区分 `mtime_ns`/`ctime_ns`；路径、device、inode、容量与 SHA256 仍须相同。schema2 的两份完整历史投影分别保留时间事实和自身哈希，并单独重算稳定身份哈希及精确前后时间差。父进程核对两份历史哈希、各自 metadata/副本镜像、对应阶段的 raw 观测，以及当前文件的稳定身份；生成副本的历史时间无需等于当前时间。Core 源码/资源、owner 元数据、原安装候选及其他所有字段保持完整严格核验。同字节的 inode 或目录替换仍失败。

原始 optional-template 依赖测试会启动导入 Swift 模板的子 Python；Core 入口激活 shim，部署 helper 无条件将打包资源复制到既有文件。该调用链可以解释观测到的同 inode、同内容时间变化，但未动态捕获实际 writer syscall。旧失败回执继续保留失败及原来源身份。

自动安装控制须使用实际 SDK 的入口契约：[ModelScope1.40.3 的模型入口](https://github.com/modelscope/modelscope/blob/v1.40.3/modelscope/models/base/base_model.py)以显式 `trust_remote_code` 控制远程模型代码/插件，不能把它描述成所有预处理器通用的 `auto_install=False` 开关。外部 batch 可用有来源记录的约束文件与 [`PIP_CONSTRAINT`](https://pip.pypa.io/en/stable/cli/pip_install/)约束子进程 pip 的目标环境版本；约束不会主动安装依赖，也不证明源码来源或阻止相同版本重装。[pip 构建约束](https://pip.pypa.io/en/stable/user_guide/#build-constraints)作用于隔离构建环境，与目标环境约束不同。约束文件应保留实际路径与前后摘要，冲突须明确失败；运行器不改官方测试、模型 requirements 或超时来避开冲突。

外部测试目录由 `tools/test_materializer.py` 准备。选中 `tests/megatron/test_ray_gkd.py` 时，按原相对路径补入固定 ff512877 的三个 `examples/ray/gkd/*.yaml` 和原 LICENSE；snapshot/tests 与锁保持原样。独立资产清单和已审查 Git blob 共同校验来源，拒绝缺失、改写、重新签名的内容、越界路径和符号链接。worker 与父进程均保存执行前后资产身份，测量来源包含 materializer、清单、YAML 和许可证；资产或清理失败仍写失败回执。host 回归通过原始 YAML 合约函数的精确源检查布局，使用 PyYAML6.0.2，不导入框架；它不表示 Ray/Megatron 的16个节点、真实引擎或设备已通过。

验收要求每个节点完整 setup/call/teardown 真实通过、独立 oracle、数值断言审查以及双方逐节点张量驻留 trace。通用官方 runner 现按节点采集实际测试张量、来源、生命周期与进程范围，JSONL 原始 trace 和摘要均写入仓外。它不创建节点探针，不强制同步，不观测不透明的 C++ 临时值；未物化张量、纯主机节点及未完整观测的 worker 不会生成设备通过资格。详见[support 记录](../support/README.md)。

观察器在完整写入、flush 和关闭 trace 后，以固定1MiB分块计算原文件 SHA256，再发布节点回执；文件大小不再决定哈希步骤的内存分配。全部原始行、顺序、观测数和哈希语义保持不变，不采样、不限制观测数、不缓存 Tensor 值。读取或关闭失败仍禁止发布成功回执；原始 trace 中的 passed 生命周期不能替代缺失的 worker 回执或独立审计。大文件哈希的 host 回归不授予模型、设备或整库验收。

Ascend 使用 `--device ascend`，实际 Tensor device 为 `npu`，Jittor 构建与 dispatch 后端为 `acl`。在调度器分配的设备上显式设置 `ASCEND_RT_VISIBLE_DEVICES`（`srun` 可提供 `SLURM_STEP_GPUS`，不能假定 `SLURM_JOB_GPUS` 存在），加载已核验的 CANN 环境；两侧均记录真实板卡序列号、PCIe、原生扩展或安装回执及执行前后设备身份。`--default-device` 显式配置官方默认 Tensor 工厂到目标设备，显式 CPU 输入仍保持 CPU；记录 seed 和该作用域，不修改上游源码或将纯主机测试冒充 NPU 计算。

默认配方固定 Transformers 4.56.2 与 TRL 0.26.2。历史 Ascend 配方使用 Transformers 4.57.6，以支持 Swift NPU 补丁导入 `transformers.models.qwen3_vl_moe`。该导入检查仅适用于历史配方。探针先记录已物化 Tensor 的物理驻留，再执行标量 `.item()` 读回；测试观察器不读回 Tensor，仅缓存源码路径解析，并在节点结束时复核来源与路径绑定。全部文件使用 pytest importlib 导入模式，避免不同目录中的同名官方模块互相覆盖。

Ascend 官方单测另按[本地框架来源锁](../support/ascend-unit-recipe.json)安装 core/compat，修复公共默认 NPU 设备查询、ACL 半精度 `log_softmax` 输出类型及 dense `torch.testing.assert_close` 比较契约，并提供有明确边界的 POSIX CPU 共享存储、fd IPC 与公共多进程子进程初始化。首次 CPU 共享要求非空、连续、独占存储；父进程已有的私有 ACL 锁页缓冲若在子进程中没有映射，仍不能继承使用。NPU 上共享接口维持原生 no-op 契约。本地来源锁更新至 `d8aa8030cfabe019c3a11857384971086cb8a796`，绑定以507742d为前置的外部 bundle 和 31 份源码 blob。合成源码接入昇腾种子路由、动态损失缩放与实数注意力伴随矩阵。公共 PIL 转换经 Torch frontend，保持 dtype、像素、副本与 default-device 契约；可选 `multiprocess` 的 after-fork 注册改为惰性加载，并按 backend/PID 去重，保留 stdlib 边界。该锁仅声明源码配置，host 检查不能证明已安装此提交或已完成设备验收。公共依赖 URL 继续指向可获取的507742d基线；来源锁中的修复提交仅保存在本轮外部 Git bundle，不声明已发布到远端。先在仓外 Git checkout 中验证并导入 bundle（需要锁定的父提交），核对最终提交与修改文件哈希，再将两发行包从该 checkout 的真实 VCS 安装到独立环境，最后以 `--no-deps` 安装集成 wheel。执行器检查实际 VCS/RECORD 和每个运行时修复文件的哈希，并在运行前后核对完整来源锁；源码包构建清单的哈希保留在来源锁和 bundle 中，另经源码包检查确认，不伪装成已安装模块。未准备本地源码时会失败。此锁仅用于官方单测，不改写历史 CPU/CUDA 来源或训练协议的固定来源。

候选使用框架提供的 `JT_NO_SIGNAL_HANDLER=1`，由 `PYTHONFAULTHANDLER=1` 保存崩溃诊断，避免默认 fork 的符号化辅助进程进入单进程采集；编译多进程也显式关闭。实际测试创建的进程和线程仍被记录为未完整覆盖，不能据此授予 NPU 支持。

采集器将精确类型的内置字符串、数值、字节序列和 `None` 作为无张量叶子，避免在导入结构扫描时逐对象检查大量源码文本；标量子类仍按实际对象检查。容器每次都检查当前内容，后续插入的张量仍会被观察，不缓存“此容器无张量”的假设，也不限制事件或观测数量。帧资格按文件名、模块名、测试根目录和模块前缀规则缓存布尔结果，并在每个节点开始时清空；新键仍先解析源码路径，再以框架模块名短路路径归属检查。同一节点已登记的源码不在每次事件中重复检查文件存在性，节点结束时仍完整复核文件、摘要和路径绑定。

最终执行JSON同时保留独立worker回执及父进程退出状态；原生扩展崩溃、超时、空回执或子进程退出前的伪成功不会变成通过。原始trace可用下列入口重新审计：

执行器在删除外部测试目录前关闭其实际拥有的进程树。Linux 使用独立 session 和仅监管该 worker 的 subreaper；按内核子进程列表追踪后代，包含另建 session 或父进程退出后的孤儿，并通过最初持有的 pidfd 定向终止。遍历父分支前后核对其原始身份和 pidfd 存活；PID 被复用时丢弃该分支并重试，持续变化则记录失败，监管器回收后也不按旧 PID 重新接管进程。监管器在启动 worker 前设定父进程死亡通知，控制器被操作系统终止后也会收束其拥有的后代。Windows 先挂起 worker，加入专属 kill-on-close Job Object 后才恢复执行，并等待已拥有的进程句柄真正终止。超时仍返回124，取消返回130，启动、监管或清理失败均保留非零结果；正常退出后遗留的后台进程也会被收束并记录为失败。`process_control` 保留实际启动PID、监管器/worker退出状态和清理结果；原始worker JSON及其SHA256保持独立。进程收束不补足张量、线程或多进程的设备观测，也不授予设备支持。

原始 JSONL 使用有界 64 KiB I/O 缓冲，保留全部观测及其序列化顺序；节点开始、每个生命周期报告、观测错误和节点结束均显式刷新。完成或异常清理时先刷新并关闭文件，再发布 placement 回执。写入、短写、刷新或关闭失败均拒绝该节点；强制终止可能留下不完整 trace，缺少完整原始审计及 worker/launcher 回执时不能通过。本改动只调整文件 I/O，不增加张量求值、同步、采样或观测数量上限。主机写盘测量不证明整项测试提速或设备支持。

```bash
python tools/check_unit_evidence.py --input "$STATE/official-jittor.json" --output "$STATE/official-jittor.audit.json"
```

审计重新核对原始字节、锁定测试源码、生命周期、物理驻留和launcher/fallback闭环，不依赖已清理的测试临时目录。审计退出0仅证明原始证据完整性，不自动授予设备支持；仍需独立原生参考、安装和硬件身份以及实际数值断言审查。仅有收集结果或纯主机节点不能代替NPU计算。

[主仓历史报告](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/results/2026-10-15-swift-trainer-installed-source.md)保留其 `606b602e…` 测量基线：tiny Llama FULL SFT 三步在 CPU/CUDA 的有界 L3，模型族 1/222、Trainer 1/13、task 1/5。历史 Swift 自带 LoRA 与本仓 Trainer `tuner_type=lora` 也不能混同。

本地 `tool-contracts` 场景只覆盖受控 fixture 与工具负向测试，作为维护记录保留。

**代表配置验收**：每项任务在运行前选择当前硬件可执行的代表脚本、模型/checkpoint、dtype、device、容差及目标验收等级，并与相同配置的独立原生 PyTorch 参考比较。指标任务可不涉及模型/checkpoint，但须声明具体指标、输入和状态。以选定配置为验收范围。其他配置保持未验证；部分验证记录已覆盖的配置。

## 交互输入和子进程退出

对需要读取标准输入的官方测试，可在单个明确的 `--node` 后附加 `--stdin-file "$STATE/answers.txt"`。可以选择整个文件，前提是 pytest 实际只收集到一个测试。执行器会拒绝测试套件、多个选择或仅收集模式。请使用仓库外的 UTF-8 文本，并保留原件供复核。启动器和工作进程记录解析后的路径、字节数及 SHA-256 摘要。测试必须读完整份输入才能通过，复核工具会重开原件核对身份。测试本身可能回显内容，请勿写入敏感信息。

Linux 工作进程成功退出后，监管器会在既有宽限期内等待子进程正常关闭管道。超过期限仍有存活子进程时，监管器继续清理并将本次执行记为失败。中断、超时和工作进程失败的处理方式不变。

密封清单可同时包含一个已验证的 `local-model-alias-v1` 模型别名和独立的 `dataset` 回执。模型副本须与原模型标识及来源文件字节一致，各数据集分别核对准备回执及身份信息。清单拒绝重复模型和混用其他模型回执类型。

## 官方测试的显式在线输入资产

官方 runner 默认将四个 SDK 开关（`HF_HUB_OFFLINE`、`HF_DATASETS_OFFLINE`、`TRANSFORMERS_OFFLINE`、`MODELSCOPE_OFFLINE`）设为 `1`。数据已经缓存时，SDK 仍可能需要实时 Hub 元数据重建带哈希的 builder 配置。审查过的整文件输入流程可显式使用 `--allow-network-assets --asset-manifest "$STATE/inputs.json"`，将 worker 四个开关统一设为 `0`。原测试字节、SDK 调用、断言、安装守卫和张量观测保持完整。父进程与 worker 保存所选策略、实际前后开关、去除凭据的配置 endpoint，以及仓外清单的 SHA256；成功 worker 缺少这些证据仍会被拒绝。

仓外 JSON 清单包含 `schema_version: 1`、`cache_roots`（已存在的仓外绝对目录）、`immutable_files`（包含整数 `root` 索引、相对 `path`、`bytes`、`sha256` 的对象）及 `input_receipts`（包含仓外 `path`、`sha256`、`dataset`、`rows`、`content_sha256` 的对象）。输入回执必须是保留的、成功完成安装身份守卫的资产准备 JSON。已准备的 `AI-ModelScope/alpaca-gpt4-data-zh#20` 输入对应7734原始 online 回执，绑定20条预处理数据，内容 SHA256 为 `f2040a0a65c585104290d3f0e879a782aba4e9ac73500adeab16feae3a023278`；其独立 offline 阶段失败，仍保留为失败。将真实准备的 Arrow/数据载荷列为不可变文件，不伪造缓存别名，也不改 SDK 配置使其加载。

需要测试从相对路径加载已准备输入时，可显式提供 `--working-directory "$STATE/project"`。该目录必须已存在、位于仓外，并作为 `cache_roots` 中的一个完整根列入同一 `--asset-manifest`；其中每个现有文件必须由该根下的文件哈希绑定。此选项要求同时开启 `--allow-network-assets`，拒绝目录或父路径符号链接、未绑定文件、空目录、`tests/`、`pytest.ini`、许可证或官方测试资源冲突。runner 将原有官方测试及所需资源材料化到这个目录并以它作为实际 worker/pytest CWD；成功后不清理或覆盖用户输入。父进程、worker 与 raw auditor 均核对实际 CWD 及原输入完整文件哈希前后一致。未指定此选项时，原有隔离临时目录行为不变。该选项只提供经清单绑定的相对输入可见性，不授予设备支持。

已缓存的 ModelScope 模型可离线使用 `--sealed-input-manifest "$STATE/model-inputs.json" --working-directory "$STATE/model-cwd"`。清单可绑定完整的 `model-snapshot-v1` 记录，或历史 Swift `safe_snapshot_download(model,download_model=False)` 进度记录 `swift-safe-snapshot-v1`；后者保留原始进度 JSON 与 SHA，不冒充独立 ModelScope 下载回执。两种记录都要求当前物理缓存与完整文件哈希一致，拒绝模型权重和未经绑定的文件。将独立普通文件复制到原测试使用的精确模型 ID 目录；执行前后均复核缓存及工作目录文件。离线清单不能与实时资产模式组合，也不接受符号链接或硬链接。


已有缓存中的目录符号链接默认仍被拒绝。可在仓外清单中显式声明 `"directory_alias_policy": "internal-targets-v1"`，盘点 SDK 已创建的根内别名；本工具不创建、移动或复制链接。每个目标必须是同一声明根内的真实目录，并通过普通目录路径完整遍历，文件仅按真实路径盘点一次；不可变文件继续声明真实载荷相对路径。外部目标（即使由另一根覆盖）、循环、断链、未遍历目标及盘点中改向均失败。先记录全部别名，再读取文件，最后复核原链接文字、device/inode/mode/大小/mtime/ctime 与目标身份；前后别名增删改保留为独立 `directory_alias_changes`，不隐藏文件差异。

launcher 与 worker 的两份别名边界记录必须分别一致；raw auditor 重开保留的清单并核对 SHA、策略、根目录、观测工具源码和全部路径事实。失败或被省略的记录不能借目录别名模式获得验收。本选项仅描述已有输入布局，旧拒绝记录保持原样，且不授予模型、数值或设备支持。

launcher 与 worker 均在执行前后核验声明缓存根下的文件哈希，记录新增、删除和修改，拒绝清单、准备回执或不可变载荷身份改变。失败及异常路径仍保存 after 事实和原 pytest 结果或异常。仓外批次继续固定 `PIP_CONSTRAINT` 并使用配套安装守卫；本开关只允许输入访问，不授权改包。实时 SDK 元数据、重定向及新增下载属于明确保留的在线范围；两个盘点边界的哈希相同不证明远端输入全程不可变。准备样本摘要用于来源记录，不证明后续在线测试收到相同数据。本模式本身不授予数值、训练或设备支持。

processor-only 输入使用显式 `input_receipts` 项 `{ "kind": "processor-only-v1", "path": "/external/envelope.json", "sha256": "..." }`；省略 kind 或显式 `dataset` 保留原 dataset 契约。`tools/processor_inputs.py` 将保留的原始记录组织为新的 observer-derived envelope，不调用 SDK，也不改写准备历史。经审阅的 profile 固定 progress、completion、安装前后、生成器、终态、提交记录及 batch 八份原件哈希、producer 来源、完整模型名单和 SDK 身份。未知 kind/profile、证据变化、准备失败或未完成、非空 policy events、安装差异、模型/路径/哈希矛盾及不可变载荷缺失均拒绝；同时重开原安装元数据和完整 Swift 源码，TRL 保持0.26.2。

首个 `swift-processors-7768-v1` profile 覆盖九个真实 `safe_snapshot_download(download_model=False)` snapshot，共173文件、204437808字节，包括 tokenizer/configuration、远程 Python 代码及 encoding golden，没有 `.bin` 或 `.safetensors` 权重载荷。全部原载荷均须不可变，并与完整 snapshot 盘点一致；仅精确的 `.msc`/`.mvn` 和 lock 缓存记账文件可变，仍保留完整缓存前后事实和差异。原173文件本身不含这些记账文件。v23 生成器实际断言过 Swift 源码前后相等，但只保留 completion 中的一份532文件 map；观察器不补造独立历史 before-map。实时 Hub 元数据及原 MiniMax 猫图 URL 仍属实时输入。准备回执不证明后续全部在线输入不可变，不授予原测试、数值或设备支持；CI host fixture 只用临时文件，不依赖服务器路径、模型或框架。

该 profile 在原准备计算节点的文件系统命名空间重新打开安装身份，路径、device、inode、时间及内容全部严格相等；其他客户端的 `st_dev` 差异也不会被过滤或改写。跨节点当前安装匹配未经证明时必须拒绝。

现代 processor 配方须显式选择 `--profile modern-processor-only`，只接受 DeepSeek-V4-Flash、Kimi-K3、Muse-Glimmer 和 alignment-template 四个原完整文件的 `--node tests/...py`；可逐文件或多文件执行，禁止 `::node` 子集、suite、all111、未知 profile 或任意版本覆盖。声明见 `support/unit-profiles.json`，固定完整九配方（仅 Transformers5.15.1、PEFT0.19.1 变化，TRL仍0.26.2）和额外必需 Hub1.5.0，以及四文件原 SHA 和24个原节点；默认 `compatibility.json` 九配方完全不变。执行器与原始 trace 审计使用同一 sourceguard 绑定的声明/工具哈希，保留 `unit_profile`、退出复核和 launcher 选择，核对完整实际安装身份与 Hub 版本，成功 collection 必须完整覆盖所选文件全部原节点。未知、缺失、篡改或自报版本/范围证明均拒绝；旧默认历史保持原审计规则，不迁移7778失败。

profile 保留原 backend/device 接口及 锁定的 Ascend Core 来源/硬件守卫；processor 实际 CPU 张量不因 Ascend selector 获得设备资格。首轮只有经独立正常安装检查的 Native CPU 前缀可用：继承旧集成发行包的现代 candidate 会与其精确 Transformers4.57.6/PEFT0.17.1 Requires-Dist 冲突，执行前将重开真实 METADATA 并拒绝。默认 pyproject 依赖不放宽，不伪造发行元数据、不以忽略依赖或 pip check 代替运行验收。此配置不加载模型权重、不增加 adapter 或数值/设备支持；真实原测试与独立证据仍需另行完成。

现代 candidate 使用独立的依赖配方项目 `recipes/modern-processor`，真实发行包为 `jittor-ms-swift-modern-unit-recipe==0.1.0`，模块为 `jittor_ms_swift_modern_unit_recipe`。profile 声明并经 sourceguard 绑定该包名、模块、版本和相对源码根；运行前后重开实际 METADATA/完整 RECORD，校验完整 Requires-Dist 与模块载荷，并保留原始依赖/源码身份。该包仅含版本元数据和 `check_versions()`，没有 SDK 或运行时 adapter。默认根项目的精确九配方保持原样。

任务协调者须在无 Jittor、无旧 `jittor-ms-swift` 父依赖的全新前缀中先正常安装锁定的 Ascend Core/compat，再正常安装新 recipe wheel、现代依赖和所需 vision 包，并执行完整 pip check；当前只交付源码与 host/包检查，未安装此前缀或授予运行支持。显式现代 candidate 即使处理 CPU 输入，也必须通过Ascend VCS/RECORD、31 份源码和本地 bundle 来源守卫；来源选择不改变实际 Tensor device。旧集成包的 TF4.57.6/PEFT0.17.1 Requires-Dist 冲突仍拒绝，不篡改元数据、忽略依赖或复用旧环境。原 profile 证据保留其冻结声明与工具，不迁移到新源码。

可选 Megatron/Ray 原单测使用 schema2 显式配方 `--profile optional-native-megatron-ray`，仅允许 `--backend torch`；launcher、worker、runtime 和 raw auditor 在工具导入任何 candidate 框架前核对同一 `allowed_backends`。该配方的 `integration=null` 表示真实 Native SDK，无需安装 Core 或 candidate recipe；收尾保留空 integration 载荷清单及完整工具/声明测量，原异常与安装前后事实仍落失败回执。modern profile 继续允许 torch/jittor，并保留实际 integration/RECORD/Requires-Dist/C1 来源约束；默认九配方完全不变。

该可选配方固定 Transformers 4.57.6 和 NumPy 1.26.0，以满足 MindSpeed 0.16.0 的 numpy<=1.26.0。其余七个包沿用默认版本，包括 TRL 0.26.2。额外精确版本见 `support/unit-profiles.json`。仅接受 `tests/megatron/test_megatron_args.py` 四个原 unittest 方法及 `tests/megatron/test_ray_gkd.py` 十六个原函数的完整文件选择，逐文件或合选均可，禁止节点子集、suite/all111、未知 backend/profile 或任意版本覆盖。声明锁定原文件SHA与 qualified IDs；实际 unittest 顺序可以不同，但节点集合/数量/重复检查必须完整。三份原 YAML 与许可证由既有 materializer 原字节提供。

此配置不保证20个方法体可达：新进程空 CUDA/ASCEND masks 下，TorchNPU availability 为 false，Swift 跳过 MindSpeed adaptor；真实 Bridge 的无条件 TE import 可能先使原 Megatron 类四 skip。Ray 的函数内 Megatron 导入还可能原样 early-return；原 checkpoint 路径、Message 与 Python3.11 asyncio.coroutine 问题均不补造或改写。unset mask 不等于空 mask，晚改 mask 不消除缓存；若以后需要可见NPU依赖，必须另行分配真实资源并保留副作用。该 profile 不限定 CPU，仍使用显式 device 选择和实际硬件守卫；CPU 全隐藏与 Native Ascend 原生 MindSpeed adaptor 路径各需独立实证，CPU 原 skip 不能推为 Megatron 不可执行。真实 checkpoint 是否需要转换须依据原异常另行核查，不创建空目录或替代输入。此源码/host 配置不增加 adapter、模型、训练、数值或设备支持，旧失败和冻结配方历史保持原身份。

**真实参数状态输入。** 原完整 Megatron 参数 smoke 文件可显式增加 `--argument-state "$ARGUMENT_STATE_MANIFEST"`，仅适用于 Native `torch`、`ascend`、`optional-native-megatron-ray`、完整 `tests/megatron/test_megatron_args.py`，且不接受 collection、节点子集或默认设备覆盖。`support/argument-input-profiles.json` 的 `megatron-argument-state-7882-v1` 锁定一次真实 `MegatronSftArguments(...).save_args()` 生产：15份原始来源文件、完整安装身份、532份 Swift 源码、实际作业终态与进程收尾、两份906字节配置及原37,856字节 `args.json`。外部 schema1 manifest 的 kind 为 `genuine-megatron-argument-input-v1`，包含该 `profile_id`、完整 `artifacts` 的绝对路径/SHA256，以及 `argument_file` 的绝对路径/SHA256；不能通过修改 manifest 中的哈希替换受审生产文件。

```bash
"$NATIVE_PYTHON" tools/run_upstream_tests.py --backend torch --device ascend \
  --profile optional-native-megatron-ray \
  --node tests/megatron/test_megatron_args.py \
  --argument-state "$ARGUMENT_STATE_MANIFEST" --output "$STATE/original-megatron-args.json"
```

协调者须保留真实生产环境与全部原收据，并先正规分配 NPU、配置 CANN；工具不会伪造安装版本或设备。launcher 在临时测试目录旁只复制 SDK 原字节 `args.json`，worker 与 raw auditor 重开原生产、安装、配置及参数来源，校验父子进程一致的输入前后收据。目录 `Qwen2-7B-Instruct-mcore` 的拼写来自原测试，但输入明确只是参数状态，**没有 MCore 权重，不是训练 checkpoint**；不执行模型转换或补写参数字段，也不能用于训练文件。原四个方法及断言全部保留；原 `sequence_parallel_size` 字段不一致等失败仍必须如实返回。参数输入验证与 host 检查不代表原测试通过或新增设备支持，默认配方和其他历史输入规则保持各自范围。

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

`support/training-protocol.json` 固定上游和 core/compat 源码，配套 TRL 统一为0.26.2。候选必须分别从固定 Git 提交安装 `jittor` 与 `jittor-compat`，不能用无法证明来源的 editable 安装。执行器拒绝相同解释器、旧输出目录、缺失依赖和来源不符；缓存按两侧隔离。CUDA 与 Ascend 需另行配置真实工具链和设备；Ascend 入口已接入，实际数值验收仍以新运行证据为准，ROCm 尚未接入该协议。每日 CPU workflow 执行完整协议，并在失败时保留外部日志；数值验收待完成。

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

官方 `tests/general/test_arch.py` 会捕获配置下载异常，并将错误或架构差异写入原始 `model_arch.jsonl`。执行器在关闭 worker 后、删除临时测试目录前，将该诊断文件原样保留到仓外 `<output-stem>.outputs/`；原本未生成文件时明确记录 absent，不创建诊断内容。仅允许已审阅的固定文件名，拒绝符号链接、非普通文件、盘点与读取期间替换及覆盖已有输出目录。

最终 raw 记录绑定完整文件字节数、SHA-256 和保留工具源码，raw auditor 重开保留载荷核验；缺失、改写或失败记录拒绝验收。超时或失败的原测试若已生成诊断，也保留实际文件。pytest 调用通过与配置下载成功、诊断无误、模型架构或设备支持分别记录；本文件原测试没有断言所有配置均有效，不能由调用通过推导这些结论。
