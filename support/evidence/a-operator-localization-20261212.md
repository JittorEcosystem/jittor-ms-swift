# A 组 CUDA 首错定位（2026-12-12）

本批只补诊断与修复回归。正式完整用例仍为 **42，剩余 66**；分类与 Qwen3 的 L2 均未通过。原配置、断言和容差保持不变，已通过的完整原例不重跑。

| Step | 实际 GPU | 结果与边界 |
| --- | --- | --- |
| 258462.0 | qh04，1×4090 | 旧 cuDNN 支持查询多消耗 RNG offset 2048，修复后为 0；两条新回归及两条相邻 FP16/BF16 数学回归全部通过、无跳过。真实训练 logits/loss/RNG 一致，但 189/393 份梯度不同，诊断失败。 |
| 258537.0 | qh04，1×4090 | 三次无 profile、无 mask 保留的原首微步均完成；前向/loss/RNG 相同，两对重放分别只有 204/393、226/393 梯度逐字节相同。不能将差异归因观察器。归档完成后继续源码门禁，Step 最终超时。 |
| 258466.0 | qh04，1×4090 | 两端复现各自原始 13-token prefill；embedding、第 0 块一致，首差在第 1 块。 |
| 258519.0 | qh10，1×4090 | 第 1 块最小重放严格复现各自整模型结果，采集包装器保真；首差缩到 o_proj 输入的 3/53248 个 BF16 值。 |
| 258611.0 | qh04，1×4090 | Norm、RoPE、cache 与实际 SDPA 输入数值、参数相同；Q/V stride 不同。SDPA 输出 3/53248 值不同，最大绝对差 0.0001220703125。 |
| 258806.0 | qh04，1×4090 | Native 四种 Q/V 布局各重放三次，12 次全等原 Native，均不等 Candidate。保持输出不变的 profiler 记录实际 Flash Attention ATen 调用与 CUDA 内核；布局本身不能解释首差。 |

258537 的源码门禁分别记录：Native Core 130 通过、1 失败、10 跳过、2 xfail，失败为 `test_array_migrate`；Torch Core 231 通过。structure 在超时前已有失败且无最终汇总，不计完成。上述结果不授予完整库或默认安装环境认证。

源码修复仅将 cuDNN 元数据支持查询的随机探针改为零探针，避免影响训练 RNG；实际 attention 数学未改。[个人分支提交 aac680c](https://github.com/King-Wood-Shen/jittor/commit/aac680cfa6941e2beea08ee1b2ae6b90cb9b2417) 已发布并回读精确 SHA，尚未合入核心 main。该修复不等于分类梯度保真或 L2 通过。

[机器摘要及外部回执 SHA256](a-operator-localization-20261212.json)。原始数组、完整日志和缓存留在 owner 外部证据目录，不进入仓库。失败、超时及旧比较记录均保留；耗时仅用于调度。

后续已完成的单卡诊断如下，均不增加官方通过计数：

| Step | 实际 GPU | 结果与边界 |
| --- | --- | --- |
| 258831.0 | qh08，1×4090 | 真实训练前向、重算与 28 次后向实际走 cuDNN masked GQA，fallback 0；前向/loss/RNG 保真。随后 structure bootstrap 退出 3，原失败保留。 |
| 258881.0 | qh04，1×4090 | 与真实元数据、掩码契约相同的合成输入五次前向/后向完全一致，不能解释真实训练的梯度不重复。独立 structure 完整结果 1575 通过、5 失败、4 跳过，Step 失败；未宣称全库通过。 |
| 258981.0 | qh17，1×4090 | Native 冻结原 mask 自检 995 条记录逐字节相同；以 Candidate 已存 196 个 mask 建独立条件参考，393 份梯度全采集，其中 196 份相同、最大绝对差 0.125。原末尾比较器误要求分类头 BF16 梯度为 F32，Job 失败；离线修正读取，未重跑 GPU，仍不授 L2。 |
| 259057.0 | qh06，1×4090 | 真实已存 2×2 logits/labels 上，functional/module 六种组合完整采集。Candidate 无 AMP 的 BF16/F32 loss 均为 1.3927849531173706；BF16 AMP 为 1.390625，梯度也不同，定位到显式 FP32 loss 算术被 ambient AMP 再降精度。Native 自身 AMP 亦有数值差异，不能假定修复后与其逐字节相等。 |
| 258843.0 | qh04，1×4090 | Candidate 原输出严格复现；实际成功路径是 cuDNN GQA，Native 原路径为 Flash。 |
| 258890.0 | qh06，1×4090 | Native 强制 cuDNN 的三次控制全部 53248 个值逐字节等 Candidate。仅缩小 provider 差异，不替换原 Native Flash 参考。 |
| 258918.0 | qh04，1×4090 | Jittor Flash 2.8.3 BF16/head128 运行时已构建并加载。观察器对 raw Var 调用 stride 失败；先前已保存的 warmup 输出仍有 49017/53248 个值不同、最大差 0.5224609375，不能仅修观察器后视为通过。 |

258961.0 在训练前因观察器直接比较带/不带 `GPU-` 前缀的 UUID 字符串失败，训练步数为 0；v2 用规范 UUID 解析并保留 driver/NVML/运行时三方强核验。真实训练前向与反向 mask 必须区分：跨端原 196 个随机 mask 无一完全相同；冻结随机输入后的条件参考仍有差异，不能将旧梯度直接归咎于观察器或 cuDNN。

交叉熵候选修复仅保护公共 native loss 的现有 FP32 公式，仍在独立源码版本验证；特别补测三行 mean 和 AMP 作用域内反向，防止只测分母为 2 漏掉归约精度边界。Flash 后续实验先复现旧坏输出，再只改变后端输入的连续化，数值和布局证据未闭合前不修改生产分派。已有通过阶段继续复用，原断言与容差不变。

259111.0（qh04，1×4090）已闭合 Flash 布局因果：默认与观察路径两次严格复现旧坏输出，仅在后端入口做 `contiguous().clone()`、Q/K/V 逻辑字节保持不变后，Native 差异从 49017/53248 降至 1/53248，最大差 0.0001220703125，fallback 0。旧观察器错误与大差异记录保留。编译归档共 28 文件、18,426,248 字节且全部 SHA256 核验；复制资产不代表运行时可移植认证，剩余 1 个 BF16 差异仍未授 L2。

259153.0（qh04，1×4090）完成 CE 候选修复的六个真实 2×2 functional/module 组合及 24 个 native AMP 检查；2/3 行、FP32/BF16、none/sum/mean、AMP 内外反向的完整 loss 与梯度全部等于无 AMP 控制，fallback 0。随后 loss suite 为 4 通过、11 跳过；新回归原在需要外部 Torch 的类中被跳过，已移动到独立类，尚待实际补测。权重与 ignore_index 的组合覆盖不等于不同有效类别权重已全面验收。

联合候选 `813783e` 的 259191.0（qh04，1×4090）以 TIMEOUT 0:15 终止：3 个 Flash 边界回归、1 个独立 native CE 回归均实际通过且无跳过，冻结 Flash 输出复现已验证的修正参考；Native CUDA Core 为 130 通过、1 失败、10 跳过、2 xfail，失败仍为 test_array_migrate。Torch Core 未完成，结构检查未执行，不授整库通过。源码已发布为[草稿 PR #6](https://github.com/King-Wood-Shen/jittor/pull/6)，未合入 Core 主分支。

259233.0（qh17，1×4090）逐字节复现旧 Native 六种 loss/梯度，确认固定 Torch 2.11 的实际 AMP 链为窄 BF16 log-softmax、FP32 NLL、窄 BF16 log-softmax backward。259290.0（qh06，1×4090）保留数值失败：F32 对照严格相同，但 BF16 首错位于 CUDA register log-softmax 的提前窄类型舍入，独立于 ambient AMP。参考版本和容差均未替换。

259392.0（qh04，1×4090）验证 CUDA softmax 候选 `566fd88`：新增 3 项、相邻 5 项回归通过且无跳过；6 种受控公开 log-softmax/NLL 组合的 loss、dtype 与完整梯度全部严格等 Native，fallback 0；Torch CUDA Core 231 项通过。相同分配内，未改变的 native CE 源码在真实 CPU 张量和 use_cuda=0 下完成 1 通过、0 跳过、fallback 0，解除旧零 GPU 申请失败造成的执行缺口；这不是无 CUDA 构建验证。作业最终 FAILED2:0：结构收集在外部证据工作目录找不到 benchmarks.asv，1573 项收集、0 项执行。离线模块查找已证实改从 Core 根目录执行即可解析该包；后续源码门按此修复运行入口。局部已过结果保留，结构未通过。softmax 源码已发布为[草稿 PR #7](https://github.com/King-Wood-Shen/jittor/pull/7)，未合入 Core 主分支。

分类 L2 仍缺公共 CE autocast 路径与真实训练对照。独立候选 `aa853ac` 只给窄类型 CUDA autocast、硬标签且 label_smoothing=0 接入已证实的算子组合，functional 与模块共用公开接口，权重保留 buffer；原生 CE 默认算术不变。短单卡对照已完成259475.0，具体通过范围与下一真实训练阶段见下方。42 完整项／66 剩余项保持不变，诊断和局部源码回归不计官方通过。

259475.0（qh10，1×4090）COMPLETED0:0：96 个公开 CUDA autocast CE 组合的 loss、dtype、完整输入梯度、shape 与 NaN 模式全部等 Native，fallback0；3 项源码回归通过、无跳过，含模块别名、CPU/CUDA buffer 与 dtype 迁移。源码为[草稿 PR #8](https://github.com/King-Wood-Shen/jittor/pull/8)，未合 Core 主分支。零 GPU 结构辅助259475.1在导入编译结束前随父作业完成被 Slurm 终止，执行测试0项，不计通过。下一真实原配置 Trainer 首微步259544.0已在qh04、1GPU运行，复用393冻结参数和2×54输入；已过248步L1/L3不重跑。算子诊断不封闭训练L2，完整42／剩余66不变。

259544.0（qh04，1×4090）终态FAILED1:0。Candidate两轮前向/loss/RNG/输入一致，206/393份参数梯度逐字节一致；196对前向/重算mask一致，且与旧Native条件参考相同。实际CE已等Native在Candidate logits上的1.395263671875，但模型logits仍差max0.0625。786份梯度已归档，不授训练L2。精确aa853源码TorchCUDA Core234通过；完整结构1575通过/5项基线失败/4跳过，从仓库根目录执行已解除ASV收集错误。下一259756.0（qh04，1×4090）保留完整108行分类层GEMM：Native模型logits/loss及自身GEMM已复现，Candidate采集中。完整42/剩余66不变。

259756.0终态COMPLETED0:0：两端旧模型输出及自身完整108行head GEMM严格复现；同Native隐状态/同权重给Candidate得到216个完全相同投影值，两端pooling均正确选择[53,33]。首差在上游：实际用于分类的隐状态2815/3072值不同，max1.0，relativeL2=0.0153195。padding另列且不作为分类输出。下一步在原train/AMP/checkpoint配置核对加载状态并定位首个有效token差异层；不授正式通过。

259844.0（qh04，1×4090）失败于新增观察器的外层 AMP 断言，Native 已复现旧 logits/loss，尚未执行 Candidate。Accelerate 包装器退出 AMP 后才调用外层 hook，不能用该位置的状态推断内部算术。v2 仅改为分别记录首层内部与外层上下文；259865.0（qh04，1×4090）已实际启动，Native 32 个边界和 731 份有效参数指纹完成，内部 BF16 AMP 为 true。保留旧输出硬门槛，Candidate 采集中；本段不授官方通过。

259865.0（qh04，1×4090）终态COMPLETED0:0，fallback0。两端严格复现旧模型logits/loss；731份有效参数名称、dtype、shape与字节指纹全部一致。embedding和首个RMSNorm输入/输出一致，首个有效token差异位于decoder第0块输出：105616/135168值不同，最大差0.125；按259756已证pooling规则选取位置53、33。RoPE inv_freq仅第37值差1个F32 ULP（2.91e-11），尚未建立数值因果，未替换buffer。32边界每端约10.6MB，无backward/优化器更新；下一步先要求单块重放复现各自原输出，再定位内部算子。不授官方L2；完整42/剩余66保持不变。

259936.0（qh08，1×4090）终态FAILED1:0：Native独立块复现整模型第0块，25个边界约12.2MB且观察器保真；Candidate也复现旧块输出，但第二轮自动GraphReplay warmup/capture重复调用子模块hook，新增观察器唯一调用断言失败，尚无跨端子模块数值结论。259996仅补Candidate，申请1卡、Priority排队、尚无实际Step；Native259936.0直接复用。v2只加与259865原decoder边界一致的根输出hook，不改全局重放设置、生产数学或容差，须再次通过双保真硬门槛。完整42/剩余66不变。

259996.0（qh04，1×4090）补采完成，fallback0；复用Native259936.0，双方独立块及观察版均严格复现各自旧输出。首差在Q投影，有效token50809/135168值不同、max0.5；K为7209/22528、max2，V为12321/22528、max0.03125。此前Norm输入/输出、RoPE cos/sin、mask和位置均逐字节相同。260055.0（qh04，1×4090）三条线性原算子两端严格复现，进一步证明无bias GEMM两端SHA全等；Candidate将该BF16 GEMM结果再加bias，三条又全部SHA等Native默认。Native默认True→False→True恢复后，原默认三SHA重新复现；False也改变无bias GEMM，故不能把策略干预仅解释为bias舍入或外推全部BF16 linear。参考固定Torch git70d99e9、已加载cuBLAS13.1.0，原默认参考/断言/容差不变，无官方L2信用。260107申请1GPU采Native默认BLAS/Lt API日志，最后调度快照为Priority排队、尚无实际Step；不更换provider或改生产数学。完整42/剩余66不变。

260107.0（qh07，1×4090，31秒仅用于调度）完成，默认Q/K/V三SHA严格复现。实际cuBLASLt日志记录1MiB workspace、COMPUTE_32F及BIAS epilogue，算法21的Q选择split-K=2，K/V选择16，均使用OUTPUT_TYPE归约；日志约25KB，不推断物理kernel数。当前Jittor默认记录为split-K=1／无该归约，下一短项只做任务局部单heuristic与workspace/reduction对照，生产源码未改，所有原参考与验收标准保留。另已核ModernBERT6文件及JD资产；其248更新／五checkpoint的压力与双侧原件预算未核定，按大输出后置，旧提交审批边界保留；未证明OOM／不支持，未计官方跳过。完整42／剩余66不变。

260221.0（qh08，1×4090）完成任务局部首heuristic对照：先严格复现三条旧Candidate投影，再在Native已记录的1MiB预算下请求单个vendor heuristic，Q/K/V输出共221184值全部SHA等原Native260055，max差0，两种fallback均0。记录的Q为算法21/split-K2，K/V为21/split-K16，归约值4；各算法所需workspace663552字节。属性查询与偏好设置返回状态未单独记录，保留该证据限制，不把数值对齐外推为所有偏好或运行时一致。原始数组仅884736字节，耗时仅用于调度。公共修复尚待完整梯度与checkpoint重算验收，未授官方L2，完整42／剩余66不变。

260275.0（qh04，1×4090）以FAILED1:0终止：共享候选07b05bb的三条真实Q/K/V投影全部SHA等Native，fallback0；新增CUDA回归3通过、1失败、0跳过，checkpoint重算、后端策略切换及模块热图重捕获已通过。首错在单行输入的bias梯度，64/64值不同、最大差1.125，期望为1；尚未将根因归到原始folded BGRADB、包装层或读回。真实Trainer与后续Core/原生graph-replay门禁均未启动。260328保留原源码，只隔离rows1/32的folded、unfolded和公开F backward；申请1卡，当前Priority排队，尚无实际Step。原失败保留、已过阶段复用，不授官方L2，完整42／剩余66不变。

260328.0（qh04，1×4090）COMPLETED0:0，原源码07b05bb未改。rows1/32的直接folded两遍与unfolded dW/db全部等精确数学参考；公开F backward仅rows1的db错误（max1.125），dx/dW正确，rows32三项均正确。此次显式全设备同步，不足以排除时序或生命周期问题，也不能把缺陷直接归为BGRADB。只读辅助260328.1分配0GPU，实际映射libcublas/Lt.so.12的SHA均匹配已安装12.2.5.6 wheel RECORD；Native13.1是独立环境。已归档823516825字节匹配缓存，仅算资产。260346申请1GPU，只观察真实g布局/dtype、回调返回db与叶子交接；原投影及3项回归不重跑。完整42／剩余66保持，不授官方L2。

260346.0（qh04，1×4090）COMPLETED0:0，但冷启动公开反向的output/dx/dW复现旧SHA、db正确全1，属于未复现，不是修复。该入口遗漏260328的folded两遍→unfolded一次预热顺序；没有采到回调元数据，旧失败继续保留。260388补回顺序与存活引用，生产07b05bb不改，申请1GPU，当前Resources排队且无实际Step；观察器必须先保持四输出SHA才解释边界。已过投影/三项回归复用，正式完整42／剩余66不变。

260388.0（qh04，1×4090）COMPLETED0:0：恢复原预热顺序后，baseline四输出SHA全部复现260328，含坏db。观察器未保持完整SHA，故不解释其回调返回边界；但安装回调观察器之前的第二组raw folded两次已经错误，unfolded仍正确，排除仅wrapper出错的解释。完整原件132864字节、fallback0，生产源码07b05bb未改。下一步只在任务局部检查原API返回状态与db写入范围；不授官方L2，完整42／剩余66不变。

260421.0（qh04，1×4090）COMPLETED0:0：先严格复现旧baseline四SHA。任务局部哨兵控制中，K=1算法12两次返回成功、dW正确、所有CUDA/API状态0，但64个db值全部保留哨兵，未写入；rows32算法21两次则64值全部正确。指针均256字节对齐。保留额外填充/同步的时序边界；这与NVIDIA CUDA12.3Update1公布修复的K=1 BGRAD缺陷相符，当前Candidate实际库12.2.5.6。最小候选bbaaad5仅使单行db返回原上游梯度reshape、dW沿原unfoldedGEMM，新增非均匀梯度回归；260458申请1GPU，先补失败矩阵、新native回归和5guard，再真实Trainer两arm/196mask及conditioned参考比较。源码尚未GPU验收，不授L2；完整42／剩余66不变。 [NVIDIA release notes](https://docs.nvidia.com/cuda/archive/12.3.1/cuda-toolkit-release-notes/index.html#cublas-release-12-3-update-1)

260458.0（qh04，1×4090）FAILED1:0：原失败Torch完整梯度矩阵通过，新native非均匀梯度回归通过，guard五项中4通过/1失败，无跳过。单行梯度修复已在这两项范围验证；嵌套warm replay的outer首输出为全1（15/16差异、max2），发生在policy变化之前，真实Trainer未启动、196mask未采。448c771只在外层host DAG捕获期间展开inner普通算子，以保留输入依赖；后续replay不全局关闭。260481申请1GPU，先冻结旧call配对，再原失败guard和新增变化输入测试，随后原Trainer两arm/196mask及conditioned比较；六个已过源码节点复用。完整42／剩余66不变，完整轨迹L2和独立分类L4继续单列。

260481.0（qh04，1×4090）FAILED1:0，新增采集器在torch存在性检查就停止，配对臂0、源码测试0、真实Trainer未启动；这不是数值失败。显式runtimeRoot可发布独立Torch命名空间，即使SHIM=0，不能据presence或owner单独断言jt原生入口被替换。v2保留原启动环境，核实际jt.Module/nn.Module/GraphReplay身份并记录Torch来源和owner，旧错复现与新路径精确门不变。260509申请1GPU继续，448源码未变；已过六项复用，完整42／剩余66不变。

260509.0（qh04，1×4090）已终态FAILED1:0：旧/新嵌套依赖配对通过，原失败guard与新增输入依赖测试2通过、0跳过，连同复用六项共八项定向源码节点通过；Core/Smoke全套尚未完成。真实Trainer两臂各393梯度，196前向及196重算mask全部采齐并与Native条件输入一致，但只有212份梯度字节相同、181份不同，观察器完整保真失败。260558.0（qh10，1×4090）COMPLETED0:0仅表示递进诊断完成：尚未安装mask观察器的两次基线已有183/393份LoRA_B梯度不一致，前向/loss/输入/RNG一致，因此没有继续空profile或mask保留臂，不能将差异直接归因于观察器。两基线仍共用原forward hook，并非完全无观察执行。无正式L2或L4新增，完整42／剩余66不变。下一260623.0已在qh04、1×4090运行：复用真实投影/RoPE/mask重建attention，先核旧前向，再对固定非随机合成dOut做八次完整backward重复；缺真实dOut，不冒称训练backward复现。

260623.0（qh04，1×4090）COMPLETED0:0：冻结投影沿原RoPE和真实mask重建后，attention前向SHA严格复现259996.0旧边界。重建provenance及另行物化两种构造实际layout均为0，各八次完整dQ/dK/dV逐字节相同，50份原件共16588800字节逐SHA核验，RNG未变、fallback0。dOut为固定非随机合成输入，因此仅证明此输入/布局/上游梯度下的内核自身重复性，不证明整模型或原训练backward。未启用deterministic选项、未改生产数学；实际loaded maps确认cuDNN库位置，安装版本frontend1.32.1/cuDNN9.27.0.42。下一260639.0（qh04，1×4090）检查三组原LoRA参数及原2×54×1536输入：直接/checkpoint、dropout关闭/0.05各八次，使用合成上游梯度、无mask观察器、不作优化器更新。正式完整42／剩余66不变。

260639.0与260661.0（均qh04，1×4090）已COMPLETED0:0：原首层三组LoRA参数和2×54×1536输入，以固定合成上游梯度分别检查三输出与单concat输出；直接/checkpoint、dropout0/0.05四组各八次，全部完整B梯度逐字节一致，A/输入梯度均为零，各96份原件/2MiB逐SHA核验。单输出复用同Candidate CUDA seed/offset，无dropout梯度严格等三输出参考；两协议均未复现整模型的183份差异。它们不是原训练backward或完整观察器保真，未改生产数学/dropout/容差、不授官方L2。分类保留失败及恢复条件：需要真实上游dOut或保留整模型依赖后继续；先切资产齐备的Nemotron。

下一Nemotron缺项260670.0已在qh04、1×4090实际运行。申请前11份精确资产（含8381129342字节权重）全SHA、依赖/CLI与15792份缓存身份已核；旧同配置steady peak约8.4GB，仅作排程依据。Native旧15-token/33stage/logits严格复现，17个全token内部边界约5.1MB，观察前后logits/stages逐字节一致。当前448c771 Candidate在同分配初始化；旧700275来源单列，不伪称同一基线，不重跑已验L1/L4。完整42／剩余66不变。

260670.0（qh04，1×4090）Native旧输入/33stage/logits及17边界观察器保真已过；Candidate在模型加载时触发32GiB主机cgroup OOM，MaxRSS33524940KiB，未进入前向，不记数值失败或GPU显存OOM。260700.0（qh10，1×4090）完成Native公开首Norm自身重放与真实aten GPU统计：FP16/FP32的mean/rstd相同，使用该统计量的分步仿射有57个FP16差异，最后一次IEEE FMA则全部46080个FP32/FP16值严格复现。260711.0（qh04，1×4090）原核及只读统计观察器严格等公开输出、fallback0；实际Jittor统计下，任务局部FMA使58个差异降为3个，Native统计加FMA为0。所有原件逐SHA核验；这些是诊断，不授官方L2。最小候选33d0587只使CUDA推理LayerNorm的仿射步骤显式FMA，保留归约及双精度溢出回退，新增公开接口的两种行布局/F16/F32回归，尚未GPU验收或发布源码。260745.0已在qh04、1×4090、64GiB主机内存运行：先四项CUDA源码回归和公开算子硬门，过后只补Candidate原15-token/FP16模型并复用Native260670.0，再跑Source Core CUDA；Core/Smoke未通过不冒称发布门已过。完整42／剩余66不变。

260745.0（qh04，1×4090）终态FAILED1:0：三项原CUDA回归通过、零跳过；新增回归在“输入必须区分舍入路径”的检查失败，尚未比较输出，原模型和Source Core均未启动。问题是新测试系数未覆盖实际GPU的舍入边界。df9765b只调整新回归的输入系数，所有断言、生产核和原三项测试不变；CPU验证目标倒数附近四个FP32值均有FMA/分步差异。260762.0已在qh04、1×4090、64GiB主机内存实际运行，只补新增用例，三项通过复用；过后同分配继续公开算子硬门、Candidate原配置L2和SourceCore。补核历史241060.0/241067.0主机峰值分别48741112/48727848KiB，原请求均64GiB；此前32GiB预设不足已登记。完整42／剩余66不变，源码仍待GPU验收与发布。

260762.0（qh04，1×4090）完成第四项CUDA回归和公开FMA算子硬门，原模型及只读观察器运行完成、逐字节保真且fallback为0；比较在参数身份门停止：四份LayerNorm参数仍FP32，Native为FP16，不计L2。查明旧已验1adf60a构造器修复未纳入当前源码，现已原样复用为8ffdc03，并新增默认/显式dtype回归4b2498c。260775.0已在qh04使用1×4090、64GiB主机内存实际运行，先验证构造器，再仅补Candidate原配置对照；Native260670与四项原回归复用。完整42／剩余66不变，Source Core/Smoke和源码发布尚未完成。

260806.0（1×RTX4090）已COMPLETED0:0，补齐tests/train/test_train_eval.py::test_train_eval_loop独立Native侧L1/L3：原batch5、20updates、checkpoint5/10/15/20全部保留；四次真实GSM8K各10样本，指标0.1/0.2/0.3/0.4，没有被吞掉的EvalScope错误，JUnit1/1零跳过。最小兼容修复只在私有PYTHONPATH使用EvalScope1.0.2及ANTLR4.9.3，Native Torch2.11.0+cu130/Transformers4.48.3与原断言不变；旧252273评估失败保留。约4GiB检查点在节点scratch完成保存、SHA和CUDA optimizer存储元数据核验，持久保留458345字节必要证据。Native单侧通过不等于Jittor或整项通过；L2/L4继续开放，耗时与采样显存只供调度。完整42／剩余66不变。另260775.0原Nemo参数身份及观察器保真通过、fallback0，但47989/256000 logits超原容差，保留L2失败；四项原回归与新增dtype回归通过，Source Core Native130通过/1既有fallback-error失败/10跳过/2预期失败，Torch Core仍运行，Smoke与源码发布未完成。

260775.0已终态FAILED1:0：原Nemo数值比较仍失败，47989/256000 logits超原atol=rtol=0.01；参数身份/观察器保真通过、fallback0。Layer21两次残差在两端各46080元素均严格等于精确求和后一次FP16舍入，不能据首次超差位置修改加法。Source Core最终为Torch CUDA234通过，Native CUDA130通过/1既有CPU回退策略冲突失败/10跳过/2预期失败；五项定向回归通过，但Core不能宣称全过，Smoke与源码发布仍待完成。下一不同node的Jittor原例tests/train/test_train_eval.py::test_train_eval_loop已由260840.0在1×RTX4090、64GiB主机内存实际运行，原20updates及四次10样本GSM8K评估均保留；复用已验Native260806.0，仅新增只读设备/微批形状与fallback元数据观察。GPU前11精确模型文件、595 SDK文件、15792缓存文件、独立Native收集及入口已核；上卡空闲24080MiB，要求至少23GiB；计划21.5GiB仅为排程估算，非实测或性能验收。大检查点留节点scratch、必要证据有64MiB上限。正式完整42／剩余66不变。

tests/train/test_train_eval.py::test_train_eval_loop现已补齐两侧原例L1/L3：Native260806.0与Jittor260840.0均为实际1×RTX4090、COMPLETED0:0、JUnit1/1零跳过，原batch5/100样本/20updates/checkpoint5、10、15、20及四次各10样本GSM8K评估不变。Jittor676参数和1缓冲均CUDA，20微批最大编码长度366，最终fallback0，记录loss/grad_norm均有限且梯度范数非零。Jittor四次评估0.3/0.3/0.4/0.3，Native0.1/0.2/0.3/0.4；两条独立训练轨迹未受控对齐，不授L2。L4适用性/契约仍待核，冷启动耗时及采样显存不计性能通过。兼容修复仅私有EvalScope1.0.2/ANTLR4.9.3；真实Jittor优化器保存为portable pickle而非NativeZIP，后置归档器已在两种真实旧检查点验证后补格式识别，仅解析opcode、不反序列化执行，不改在途原测试或数学，旧版/新SHA及修订回执均保留。Jittor实际5.659GB检查点位于节点scratch，必要证据464849字节。源码功能分支support-unit-a-bf16-linear-vendor-20261213已推送并回读4b2498c，供复查；Smoke、PR与源码main合入尚未完成。完整42／剩余66保持不变。

Nemo Welford诊断260886.0在qh04实际单4090失败：公开LayerNorm仍逐字节复现260711.0的FMA输出，与Native仅3个FP16元素不同；新核因任务局部自定义声明位于cuda_src而编译失败，尚未执行Welford，不能判数值失败或通过。仅将诊断声明移到cuda_header后复测；生产代码、冻结输入及容差均未改，Native260700.0统计直接复用。 v2的260900.0亦在新核执行前失败：整个核移到头部后，框架标量别名不可见。v3只将纯float结构体及辅助函数放入头部，主核保留cuda_src；两种独立CUDA语法检查在零GPU、无框架导入条件下通过，不算CUDA执行通过。 最新复测260914.0终态为COMPLETED，实际单4090；诊断完成=True。具体模式的均值、逆标准差和输出逐字节比较见JSON记录，不计官方L2/L4。 260914.0在qh04单4090以COMPLETED0:0结束，两变体的15个均值、15个逆标准差和46080个FP16输出均与260700.0原始CUDA参考逐字节一致，回退0，实际原始数组276720字节；原公开核的3个差异在任务局部Welford实验中降至0。生产修复与完整模型L2尚需独立复测，本诊断不授官方通过。 A完整42／剩余66不变，保留原完整模型L2失败与已过L1/L4。

260935.0（qh04，1×RTX4090）在基线4b2498c加两文件SHA锁定的未提交Welford补丁上，五个CUDA归一化回归全过／零跳过，公开首Norm的46080个FP16值逐字节等于Native。但原15-token完整模型L2仍失败：256000个logits有33047项超原atol=rtol=0.01，max_abs=0.0625；自身观察器保真、layer21参数指纹一致、fallback0。最后token的embedding相同，第0块输出已有394项细小差异（max_abs3.0517578125e-05），首次超容差采样阶段仍22。此为逐层线索，未证明首个内部算子；不能把首Norm修复外推整模型通过。Source Core仍在运行，结构门禁与Smoke尚未完成，源码补丁尚未提交发布。下一首块只读边界采集已离线就绪，复用这五个回归，核实际attention/mask/RoPE/cache及原参考保真后定位；同键260935仍在途，不重复提交。A完整42／剩余66不变。

终态更新：260935.0 的归一化五项 CUDA 回归通过，但整模型 L2 仍失败；Source Core 为 Native 130 过／1 失败／10 跳过／2 xfail、Torch 234 过，结构检查 1574 过／6 失败／4 跳过，layout 通过，Smoke 未跑。自有新增梯度路由登记漏项已在 Mac 修正、五条直接静态断言通过，正式复测待完成；其他失败保留，源码补丁未发布。260990.0（qh04，1×4090）两次真实分类微步的十份实际注意力反向张量逐字节一致，但393份参数梯度仍有181份不同，最高差异层为25，不能判观察器保真或归咎第26层cuDNN。261037.0（qh04，1×4090）完成首块采集：Native严格复现旧11边界；Candidate严格复现260935完整logits与stages；两端自身观察器保真、参数指纹一致、fallback0。embedding、首Norm、Q/K/V投影及cos/sin逐字节一致；首个已采差异为O投影输入174/46080个值、max_abs=6.103515625e-05。首个内部算子尚未确定，下一步无模型重放原RoPE／空DynamicCache／GQA／SDPA并先要求各端复现自身原输出。当前服务器Home可用0字节，本组没有在途CUDA作业；不申请无法可靠落盘的作业，先在Mac准备入口和保存终态，恢复条件为持久日志与证据预留空间核验通过。A完整42／剩余66，不新增官方通过。

随后空间恢复：Home离线预检可用3979345920字节，已核冻结输入、原TF源码、匹配缓存和三文件源码快照。262128.0已在qh04实际使用1张RTX4090、CUDA/NVML UUID一致，正在独占scratch初始化后执行无模型注意力重放及梯度路由正式pytest；无权重加载或下载，各端证据预算4MiB。先前0字节是已解除的空间快照，不能将本次运行中状态计为通过。

262128.0终态COMPLETED／0:0（qh04，1×4090）：两端无模型注意力重放均严格复现各自261037原输出，自身观察器保真；RoPE后Q/K、空缓存更新后的K/V及GQA展开后K/V全部逐字节一致，首差确定在SDPA输出174/46080个FP16值，max_abs=6.103515625e-05，该局部差异无值超过既有0.01容差。它解释首个算子边界，不等于整模型L2通过；33047个最终logits超容差的原失败保留。Candidate fallback0，每端1413120字节原件已核SHA。梯度参考路由正式pytest18项全过、零跳过，自有登记缺口已补；原Core／结构其他失败与Smoke未完成继续保留。下一步先核实际SDPA后端，Native默认路径必须复现原输出，再记录CPU profiler算子事件及受控后端差异；Candidate只读后端身份，不改数学或原测试。A完整42／剩余66。

262160.0终态COMPLETED／0:0（qh04，1×4090）：Native CPU profiler确认默认aten::_scaled_dot_product_flash_attention，强制Flash逐字节复现默认输出；Candidate实际为_cudnn_fused_attention，Flash记录no_backend两次。Native强制cuDNN及Efficient两个输出均逐字节等于Candidate原输出，完整复现此前174值差异；两端自身参考、观察器均保真，fallback0。结论是本冻结输入的后端选择数值差异，不能据此把cuDNN实现判错。原L2最终logits失败保留、计数42完整／66剩余。已核现有Flash2.8.3的2595个源／头文件共55961516字节与旧SHA全部一致，FP16 hdim128源码齐备；下一步在独占环境启用现有公开可选Flash桥接器，比较同一冻结输入与原Native默认Flash，先不改生产数学，不重跑18项路由或五项归一化通过证据。

262180.0（qh04，1×4090）终态FAILED1:0，首错是只读采集器把Flash返回的原生jittor_core.Var当成带stride()的Torch对象。FP16扩展已经构建，未观察／观察两次输出逐字节一致；已保存标量记录为相对Native104个值不同、max_abs0.000244140625、局部原容差超限0，但完整原始数组／路由未落盘，不能授L2。旧失败保留。任务局部v2仅在存在可调用stride时读取它，否则记录null及真实类名；不改生产数学或容差。下一分配先完成该微项原件采集、actualFlashhits／fallback／自身保真门槛，通过后同一分配立即加载精确模型做完整原15tokenprefix的Candidate-onlylogits／stages对照；Native261037及Source5+18直接复用。A42完整／66剩余。

262230.0（qh04，1×4090）终态完成：FP16 Flash 观察器元数据修正已验证，自身输出逐字节一致、真实 Flash 命中2次、fallback0；但与 Native 仍有104项不同。接续同分配的原15-token整模型采集命中Flash64次，256000个logits仍有30651项超原atol=rtol=0.01，max_abs=0.0625，不能计L2通过。262274.0（qh04，1×4090）失败于任务观察器新增的生成buffer逐字节门槛，两次自身logits的SHA相同，但当次参数指纹尚未落盘，原断言未执行。纯文件复核历史257281：399参数全字节一致，唯一FP32 rotary buffer仅一个值差2.9103830456733704e-11，满足既定FP32容差；此历史核验不能替代当前参数证据。v2先保存当前原件，再严格核参数字节与既定buffer浮点容差，BF16 logits门槛保持不变。262390.0已在qh04实际使用1×4090运行，复用Native参考，不重跑已过L1。另从Native固定提交的上游构建文件查明其Flash带UNFUSE_FMA，而当前Candidate默认未带；262355.0在qh04实际使用1×4090，只增加这一任务局部编译宏并核编译对象，微算子先要求字节复现，成功才在同分配继续整模型。该宏尚未证明是完整根因，生产源码未改。两个在途Step均不计通过；A完整42／剩余66。

262355.0（qh04，1×4090）终态COMPLETED0:0，实际6个CUDA编译单元核实只增UNFUSE_FMA。注意力微重放及整模型中第0块的所有已采内部边界均逐字节等于Native，自身观察器保真且fallback0；但完整15-token前缀的256000个logits仍有46256项超原0.01容差，max_abs0.0625，L2仍失败。原始逐层末token数组的stage0–3相同，stage4首差1396项；它只定位末token采样阶段，未证明更早各层完整序列一致。接续262423.0已在qh04真实分配1×4090，保留原15-token输入和两端各自整模型输出复现门槛，采第3块内部及前四块完整序列边界；不重跑原L1。Qwen3的262390.0继续运行。原cuDNN/默认Flash失败和源码待验门禁均保留，A完整42／剩余66。

262390.0（qh04，1×4090）终态COMPLETED0:0，修正后的只读采集器严格复现旧自身logits，两arm逐字节相同；当次399参数与Native逐字节相同，生成FP32buffer仅一值差2.9103830456733704e-11且满足原容差，状态指纹及39份数值数组已保存并核SHA，实际Flash命中72次、fallback0，持久数值证据约5.67MB。数值验收仍失败：151936个logits中118796项超既定BF16 rtol0.016/atol1e-5，额外原诊断guard超123749项，max_abs0.46875。38边界离线比较确认embedding相同，block00输出431项不同，其中65项超原BF16门槛，未执行原完整断言。单宏受控对照已离线就绪并提交Job262443，请求1卡，提交时实际Step及分配卡数尚未确定；该版本只增加UNFUSE_FMA，保留模型、原前缀、生成配置、两arm自身保真门槛和既定容差，旧默认编译结果保留。另有262423.0在途；A完整42／剩余66。

262423.0（qh04，1×4090）终态COMPLETED0:0，两端各自完整模型输出及观察器均字节复现，实际单宏编译核验通过。完整序列证明decoder0、1块全字节一致，第2块已有283项不同、max_abs0.0001220703125、局部0项超0.01容差；其末token恰好相同，因此旧末token采样的stage4首差不等于首个完整序列差异。第3块输入已不同，不能据其后续差异认定算子首错。整模型L2仍失败46256项。262443.0（qh06，1×4090）单宏对照终态完成，399参数、两arm自身保真、生成buffer原容差、6个实际CUDA编译单元及fallback0均核验通过；Qwen3完整embedding和第0块恢复字节一致，首差移到第1块，但logits仍100143项超原BF16门槛、额外guard超106217项，max_abs0.3125，不能计L2通过或把该宏直接发布为全局修复。接续262464.0和262496.0均已在qh04各实际使用1×4090：前者只重放Nemo第2块，后者只重放当前Qwen第1块并复用已过Native258519；均以各端原完整块输出字节复现为前置。Nemo离线提取先因错误假设存储FP16而停止，核实原checkpoint为BF16后按原运行FP16转换重提取10参数、约164MB，首错和存储/运行SHA保留；Qwen11参数约202MB沿用原切片索引，不新复制权重。单块显存4GiB为保守估算，尚非实测峰值；不重跑原L1，不改生产默认数学或容差，A完整42／剩余66。

262464.0（qh04，1×4090）两端独立第2块均字节复现各自完整模型输出，观察器及各10份FP16参数通过；输入Norm和Q/K/V投影相同，首个已采差异是o_proj输入1个FP16值、max_abs1.9073486328125e-6。接续无模型262554.0（qh04，1×4090）终态COMPLETED0:0，严格复现原注意力输出；RoPE后Q/K、缓存K/V和GQA展开全字节一致，首差已定位SDPA输出1值，fallback0、6个实际UNFUSE_FMA编译单元核验通过。固定Native也使用Flash2.8.3，5个关键头文件与当前副本字节相同；这只证明所查源码身份，不证明二进制编译选项。262496.0（qh04，1×4090）CUDA第1块及14模块采集已通过保真门槛，但启动脚本将Native链接嵌入预建目录，离线比较FileNotFound导致原Job FAILED1:0；独立恢复目录已完成原数组比较，无新GPU，失败原件保留。Qwen的Norm/QKV/QKNorm和cos/sin相同，o_proj输入1个BF16值不同，当前旋转后Q/K尚未采。已原样保存约64.9MB/1115文件的部分CUDA缓存并核全部SHA；Flash运行库本体位于另一临时路径，未包含，不能宣称完整可迁移缓存。下一单轴262629.0已在qh04真实使用1×4090：仅去除use_fast_math，保留UNFUSE_FMA、SM89、原冻结SDPA输入和容差，复用Native/旧精度输出并核GPU输入传输及自身重复；新Flash库独立重编译，原例和整模型不重跑。生产源码未改，本批诊断均非官方通过，A完整42／剩余66。

262629.0（qh04，1×4090）终态COMPLETED0:0：原冻结Q/K/V的GPU传输及自身重复字节一致，保留UNFUSE_FMA与SM89，仅去除use_fast_math后，SDPA输出与Native全字节一致，原1个FP16差异归零、fallback0，6个真实CUDA编译单元均核实无fast_math。此结论仅覆盖该冻结算子，尚非整模型或官方L2通过。接续262675.0已在qh04实际使用1×4090，按同一精度设置运行原15-token完整Candidate prefill，复用Native261037和已通过的算子门槛；精确11资产、源补丁、运行环境、空间、配额与同键去重已离线通过，不重跑Native或原L1。Qwen下一步冻结合同已核9个当前输入边界与旧Native SHA一致，引用当前262496与原Native258519，尚未采当前旋转后Q/K；该准备不占GPU。生产源码和容差未改，本批不新增官方通过，A完整42／剩余66。

262675.0（qh04，1×4090）终态COMPLETED0:0：任务局部UNFUSE_FMA／无use_fast_math组合下，原15-token完整prefill的1×256000 logits、33×3072阶段输出及已采首块边界全与Native261037逐字节一致；自身观察器保真、参数指纹和全部原数组SHA通过，实际Flash命中64、fallback0、6个CUDA编译单元无fast_math。该结果支持继续实现可审计的显式扩展构建profile，尚未用受支持生产入口完成复测，未授官方L2／新L4，旧失败保留。分类下一诊断已离线限定到layer25 checkpoint局部VJP出入口；108-row无bias LoRA不满足两条专用Lt入口，不能泛称所有Linear已排除。完整梯度观察保真未过时只报告观察图内部边界。当前唯一在途262696.0（qh04，1×4090）继续Qwen3BF16冻结core的fast原输出保真与precise对照，不重跑原Native或L1。本批A完整42／剩余66不变。

262696.0（qh04，1×4090）原失败保留：warmup实际输出BF16、cuda:0，字节复现262496且Q/K Norm一致，但采集器要求torch.bfloat16字面串，而原生Var返回bfloat16，故元数据断言失败，未运行precise阶段。仅规范化dtype身份检查，复用该fast原件与Native258611，262734.0已实际使用1×4090补缺失precise采集，不重编译重跑已采fast臂。生产候选1753e7c已落在独立干净工作树：新增显式进程opt-in构建profile，默认official保持原flags，torch_sdpa使用UNFUSE_FMA且无fast_math，绑定真实flags与构建／缓存身份，拒绝不受控后端冒充；11项离线定向结构测试与layout通过，源码尚未发布。262749.0（qh04，1×4090）正通过正式生产配置入口复测完整prefill、真实epoch／身份查询，随后执行Core／Structure／Smoke，原始失败与退出码逐项保留。生产C2与在途Qwen旧源码工作树隔离；本批尚无新官方通过，完整42／剩余66。

新增终态核证：262734.0（qh04，1张4090）Qwen3第1块attention core的53,248个输出与Native258611逐字节一致，仅为局部诊断。262749.0通过正式torch_sdpa配置入口，Nemotron原15-token prefill的全部logits与33层保存输出和Native261037逐字节一致，参数、观察器及真实运行时身份检查通过；随后源码QA遇Slurm超时，Native Core为130通过、1个保留的基线失败、10跳过、2预期失败，Torch Core已启动但未完成，Structure和Smoke未执行。262792.0的Qwen3完整四请求原断言两端均通过，但首13-token prefill有98,280个值超出固定dtype标准，后续两请求在第46个解码位置分歧，正式L2仍失败。分类262768.0与262807.0五臂均完成；262807的2,319份归档SHA全核，两观察臂有181份梯度不一致，最高已采首差是第25层q投影LoRA-B的回传G，而输入X相同；无包装基线自身亦有差异，不能归因具体原路径算子。262822.0正用1张4090定位Qwen3分层首差；源码剩余QA已提交262833、请求1卡，尚未确认实际Step。所有诊断均不新增官方通过，完整42／剩余66，源码1753e7c尚未发布。

262822.0已在qh04单张4090完成（COMPLETED0:0）：两臂严格复现262792原logits，观察器逐字节保真、399参数一致、FP32 buffer在原容差内、fallback0；embedding及block00–09全部与Native258466逐字节一致，block索引10首次483值不同（85值超原dtype容差、0值超额外guard），block12开始超额外guard。实际logits_to_keep=1、lm_head输入[1,1,2560]，不支持以输出头M13几何解释本次失败。六份真实CUDA编译元数据已保存并逐SHA核验；尚未定位具体算子，不新增L2。下一项只重放第10块的完整13-token因果输入。源码262833.0已在qh06单张4090运行，Torch Core原10文件同会话234项通过、layout通过，Structure和Smoke继续；分类父输出U／LoRA-B输出G的五臂采集已提交262859，请求1卡，尚无确认Step。完整42／剩余66保持。

262863.0（qh04，1张4090）第10块两端原输出复现及观察器保真通过，首个同输入／不同输出边界是self_attn.k_norm：完整[1,13,8,128]仅[0,0,7,84]相差1个BF16 ULP，Native为-0.016357421875、Candidate为-0.0162353515625；输入Norm、Q投影／Norm和K投影此前均一致，后续才在attention的query token5和块输出传播。下一项仅补该RMSNorm实际归约／舍入单算子证据，不重跑Flash或完整块。分类262859.0（qh07，1卡）完成，2207份归档SHA全核；第25层父投影梯度U已不同，112组G均逐字节等于实际4×U，完整393保真仍失败。新的262887.0（qh06，1卡）按参数owner／Var.id／版本精确绑定第25层实际cuDNN backward，不用调用序号、不加Tensor hook。源码262833.0终态FAILED：Core234通过、layout通过，Structure1575通过／5个已核旧原因失败／4跳过；两Smoke因缺pytest-timeout／xdist插件在收集时失败，执行0项。已用声明精确版本在A任务局部overlay显式加载并离线严格marker收集验证；262878.0（qh07，1卡）只补两个Smoke，已进入真实执行。Nemotron旧15-token最后位置[1,256000]的0.01数值判据已满足，不外推全15位置或512解码；新profile原断言与L4仍待补。完整42／剩余66，无新官方通过。

262899.0（qh04，单4090）已从实际GPU核定位宽128 RMSNorm归约分组差异：104行中36行均值、17行inverse不同，仅1个最终BF16值不同；Native转换前值恰在BF16中点，两端RNE均正确。262915.0局部vec4原型使400行的均值、inverse、转换前值及51200个输出逐字节匹配已有Native，6个独立dtype/宽度对照均过原容差；原型不计官方通过。生产修复8d551f3已提交独立C3，262954.0（qh04，单4090）正在执行Native3、Torch5与冻结数值回归，尚未发布源码分支或授予通过。分类262887.0证实cuDNN backward的输入梯度已不同，不能归因该核；262910.0精确绑定28个checkpoint，最高第27层同hidden与incoming但returned仅差1个BF16值（4.55e-13），完整393梯度保真仍失败。正式L2审计排除Native版本栈差异，但当前196个mask、匹配update及三步数值state未齐；条件参考梯度相对L2约1.73%、前向logits最大差0.078125，仅作诊断，不放宽门槛。Source Smoke262878.0两阶段均超时，保留Native两个auto-flush失败标记，未取得最终traceback或完成证明，不计通过。Nemo262917.0因manifest路径不一致在CUDA前失败；v4实际跨文件门禁已修，262933.0（qh07，单4090）正补同分配Native基线、原Candidate断言与新profile L4。完整42／剩余66，无新官方通过。

生产回归262954.0（qh04，单4090）终态FAILED1:0：Native收集3项、执行1项、通过0项，首个jt.code因helper外层#if未被函数提取器提取，留进运行函数内形成非法嵌套定义，NVCC报expected semicolon；尚无数值比较，Torch5和400行／6对照均未执行。最小修复072edcf仅将guard移入helper体，保留调用guard与原归约，独立部署C4并保留C3失败原件。真实解析器旧版提取0函数／修复后3函数；无GPU的NVCC编译旧负控制复现失败，新8个plain/fused、128/96、BF16/F32对照全部编译成功，8个legacy预处理对照保留原树且无CUDA intrinsic。生产GPU回归及原Qwen L2仍待通过，不计新信用。

Nemotron262933.0（qh07，单4090）现已COMPLETED0:0：原pytest的setup/call/teardown及default/Jinja两次512上限请求断言通过。同一真实UUID、每路径2次预热+5次测量，default耗时比2.23934、Jinja2.24503均≤3，峰值比0.999136≤2，回复全等Native；324个FP16 CUDA参数及每Candidate进程6份原编译JSON已核，fallback0。原bounded last-position[1,256000]L2复用，不重采；源码QA仍非全绿，整行发布对账待完成。RMS修复072edcf的262963.0（qh04，单4090）与分类前向262959.0（qh06，单4090）已实际运行。

Nemotron已完成逐等级对账：原L1与新profile L4采用262933.0，原last-position L2复用262749.0，L3按源码不适用；源码1753已发布至特性分支并建立草稿PR9。因此该精确GPU配置正式纳入完整清单，A43完整／65剩余。SourceQA非全绿独立保留，262978.0只回溯两个auto-flush源码节点，不重跑Nemotron原例。详见[限定配置验收](a-nemotron-scoped-gpu-accepted-20261214.md)。

生产RMS回归262963.0（qh04，单4090）COMPLETED0:0：Native3项、Torch5项均零跳过通过，生产模块/provider/观察器在400行的mean、inverse、舍入前值与51200个输出均逐字节匹配Native；6个独立对照过原容差，三个H96输出另与旧262915原Candidate SHA完全一致。修复072edcf已发布至PR9特性分支，草稿及核心main未合并边界保留。原Qwen缺失L2已接续262987.0（qh04，单4090），只Candidate复用Native257281完整参考。分类262959.0（qh06，单4090）两端自身旧输出、bare/observed及393参数/RNG保真通过，70数组约19.9MB全SHA；embedding全等，decoder00有效88token有358值不同、最大.015625，实际两个pooling位置该块仍相同，下一块才超原dtype诊断。262991.0（qh13，单4090）只补真实mask/positions/RoPE与入口RNG配对控制，小于3MiB，不再采31边界或BWD。源码auto-flush262978.0两个原断言真实通过；旧Smoke失败未复现、上下文原因未明，仍不称整Smoke绿。A43完整／65剩余，无新的整行通过。

恢复核对：Qwen262987.0（qh04，单4090）终态FAILED21:0，原两臂断言通过，399参数／1buffer匹配；原13token请求0/2的各10步数值诊断与序列通过，37token请求1/3仍在decode46后轨迹分叉，最早首差已在prefill step0（95565个dtype诊断超限、maxabs.5）。不重跑已过请求，下一项只定位37token首差层。分类真实args262991.0（qh13，单4090）COMPLETED0:0，32原始记录2069270B全SHA核；hidden/mask/cos/sin完全一致，位置值相同但Nativeint64/Candidateint32差异保留，两个入口RNG干预控制及旧块／最终输出保真通过。实际26参数LoRA/checkpoint单块重放263244已提交请求1张4090，当前PENDING尚无Step，不重复原整模型采集。A43完整／65剩余。

分类实际LoRA/checkpoint单块263244.0（s1/qh04，单4090）COMPLETED0:0，两端baseline与observed都严格复现原decoder00，26参数身份/原真实输入不变；40数组24993792B全SHA。inputNorm及Q/K/V投影全等，首差为o_proj输入2个BF16值，maxabs0.00048828125，均未超现有dtype诊断；o_proj输入已差，不据此归因投影核。下一项先核有效位置及真实RoPE后Q/K/V、SDPA边界。Qwen263259.0（qh04，另一张单4090）已启动，Native37prefill两臂严格复现257281并采新38层，Candidate继续；A43完整／65剩余，不新增官方通过。

263259.0（qh04，单4090）两端37prefill原logits／观察保真／399参数／38层采集通过，末端旧CPU比较器因LongTensor/FloatTensor注解命名空间字符串不同FAILED1:0；原失败保留。独立CPU-v2仅规范这两个公开注解别名，真实参数名/default/maskdtype负控制全部拒绝，实际输入与cache合同仍严格。新参考证明embedding全等，block00首次5563值不同、maxabs.0078125；下一仅最小单块定位，不重采完整生成。分类263286.0（qh04，单4090）COMPLETED0:0，62原始数组29263248B全SHA，原块／旧18边界／观察保真全部通过；RoPE全等、真实SDPA Q/K/V/mask/scalars相同，输出仅2BF16值不同（valid1/PAD1/selected0，dtype诊断0超限）。不凭此改生产，不继续只追2值舍入；实际provider和任务质量／同噪声更新三步缺项独立保留。A43完整／65剩余。

Qwen37token第0块最小复现263324.0（qh04，单4090）COMPLETED0:0，两端各自原块输出、观察保真及11参数前后全部通过；108数组与6份真实FA编译记录全SHA，证据约21MB。inputNorm/QKV/QKnorm/postRoPE全等，首差在SDPA输出：QKV逻辑值一致，852/151552值不同、maxabs.00048828125、dtype诊断4超限而附加guard0超限。当前未记录SDPA非张量实参，保存stride属于clone后布局，不能假称live输入契约全部相同；下一仅补live布局/mask/scale/dropout/causal/GQA小记录及自身输出门，不重采14模块或完整模型，不凭此改数学。A43完整／65剩余。

用户于2026-12-14确认：Qwen3生成与分类训练暂无事前批准的任务质量样本及阈值。保留已有通过阶段和数值原件，正式L2继续受阻；不从已观察误差反推预算。当前43项完成、65项剩余不变，继续GPTQ既有门槛的复测。

GPTQ 原模板候选 L2 `263392.0`（qh13，1 张 RTX 4090）在首个量化线性层解包时因缺少公开 `torch.bitwise_right_shift` 接口失败；尚无 logits 数值比较，不计通过。先修兼容层显式绑定并做设备端定向回归；L4 仍须真实 L2 通过后才能启动。

Qwen3 SDPA 调用元数据诊断 `263380.0`（qh06，1 张4090）完成：各端旧 SDPA/block 输出和观察器保真门通过，QKV逻辑字节与传入标量一致；Q/V实际步长不同。输出852个BF16差异、最大0.00048828125、4个原dtype容差外元素保留。CPU FP64描述性参考的两端最大绝对误差同为0.0019237612633181689，均值约2.31e-5；不据此授予L2或改容差。证据75文件共5,022,066字节已核SHA。

GPTQ 显式移位接口修复 `c9f110a6e9b4` 已发布至原特性分支及草稿 PR9。`263426.0`（qh06，1张4090）CPU/CUDA 各实际13通过、0跳过，前后设备驻留与fallback0、JUnit SHA均核验；1008份packed checkpoint字段逐字节SHA一致。作业随后FAILED1:0，首错为只读采集器错误要求maskNone/causalTrue，而原TF实际传入显式mask/causalFalse；SDPA未执行，尚无模型L2结果。保留旧失败，只修采集合同，不改模型/数学/容差；已过接口回归复用。

`tests/test_align/test_template/test_llm.py::test_qwen2_reward` 实际加载 Qwen2-Math-RM-72B；`::test_qwen3_8` 实际加载 Qwen3.8-27B，并非 8B 模型。本次有界核对未找到完整精确资产，二者不适合纳入当前短单张4090队列，保留适用GPU缺项，不记为官方跳过或已证OOM。

`tests/train/test_cls.py::test_bert` 的六份精确 ModernBERT-base 文件和JD数据已重新核SHA。固定官方源码默认启用gradient checkpointing，Swift专用loader关闭reference_compile；本地配置及官方dtype解析保留FP32，不能继续按已证BF16或必经Triton编译排程。原dataset_shuffle为True，旧预检仅1980/20数量可复用。纯CPU内存内调用官方预处理、抽样及分类模板后，原1980条训练集token最大3141、P99约358.68，20条验证集最大1056；Native原sampler源证预测首批长度54/18，最长批为第38微步31/3141，仍待真实collator确认。当前空间已恢复，旧低于1GiB不再是当前阻塞；实际4090峰值、总耗时和完整checkpoint预算仍未实测，尚无新增官方通过。

GPTQ `263488.0`（qh06，1张4090）完整数值复测终态FAILED13:0：5004/151936个元素超过原atol=rtol=.01，最大差0.0546875，原始npy SHA与旧237721逐字节一致。36层实际bool因果mask逐900元素、原对象/驻留门、1008packed字段SHA均通过，CPU/CUDA13case复用263426不重跑。实际SDPA统计为no_backend36、Flash profile空、Core fallback0。记录真实数值失败；后续仅核对已有公开匹配Flash运行时适用性，不把后端缺失本身认作已定位首个数值错误。L2/L4均未通过，A仍43完成/65剩余。

GPTQ 显式公开profile `263580.0`（qh06，1张4090）终态FAILED13:0。最小GPU自检通过，模型36次FA命中、0miss/cast/fallback，6份原始编译JSON及UNFUSE_FMA/无fast-math/ABI/源码身份核验通过。相对旧TF4.48.3 Native向量仍5835/151936超出原.01/.01，最大0.0546875；原官方节点未触发。适配规范要求两端下游版本一致，因此旧跨TF源级桥只作诊断，不授最终L2。下一步补独立NativeTF4.56.2最后位向量环境前置，离线重比现存263488默认和263580profile数组；不继续投候选变体，不放宽容差。仍43完成/65剩余。

同版本 Native参考 `263657.0`（qh04，1张4090）COMPLETED0:0，50秒；真实非shim、11项下游版本与源树匹配，74参数逐值/1008packed字段/36SDPA及原30位置projection通过，未采hidden/生成/pytest。向量SHA06a9feca…作为同一参考，对既存默认263488得到5011/151936超差、最大.05078125；对FA263580得到5299/151936超差、最大.0546875，原atol=rtol=.01不变。两个配置都未过，不授L2/L4；版本前置已补齐，转首数值边界定位，不再调后端。

GPTQ 首边界诊断 `263781.0`（qh04，1张4090）COMPLETED0:0，11分38秒。37份证据共10,568,715字节全SHA核验；引用式观察器严格复现旧完整最后位向量9c9da5…，74参数值/身份及embedding查表全等。候选公开RMS2048模块严格复现自身原前向输出，并与同版本Native两个独立小模块进程的61,440个FP16元素逐字节一致，最大差0；未采Native完整模型RMS边界，不冒充该原件复现。冻结输入下RMS路径排除，下一仅查首q_proj精确packed模块；不重跑以上通过诊断、不改数学或容差。原整模型L2失败继续保留，不授L2/L4，仍43完成/65剩余。

GPTQ 首Q投影最小重放 `263888.0`（qh06，1张4090）COMPLETED0:0，9分09秒。28份证据共8,586,894字节全SHA核验；五个原packed buffer准确且前后未改，候选真实QuantLinear严格复现263781生产输出d5f98c…，同版本Native两个独立小模块的61,440个FP16元素均逐字节相同，最大差0。未重跑RMS或完整模型，未采Native完整模型Q边界，不作该原件复现声明；保留整模型L2原失败，转首块K/V、RoPE、真实SDPA及后续边界。另ModernBERT真实Native CPU writer和31923文件离线门、官方节点collect-only1项且无CUDA初始化通过；完整Native官方原例Job263929申请单4090，当前PENDING/Priority，无实际Step。原248更新/990微步/5份原checkpoint和末推理保留，不计新L1/L3/L2/L4；A仍43完成/65剩余。

ModernBERT 官方原例 `tests/train/test_cls.py::test_bert` 的独立 Native `263929.0`（qh04，1张4090）COMPLETED0:0，2分54秒，L1/L3已核验通过。16份证据共10,602,061字节全SHA；149606402个FP32参数、原FP16 AMP、22层GC、990微步/248global step、真实Adam244步（4次AMP跳过）分别记录。五份原checkpoint的138模型张量、578项optimizer叶及scheduler/scaler/RNG完整读回；原last checkpoint的20条验证推理均在CUDA完成，pytest三阶段通过/1项执行/0跳过。原CVD0赋值前后实际分配GPU UUID一致，无固定物理0声明。峰值3,458,391,040字节仅排程；不授L2/L4或整项完成，Native不重跑，下一补Jittor原L1/L3。A仍43完成/65剩余。

ModernBERT Candidate `264030.0`（qh06，1张4090）FAILED1:0：任务局部writer检查把公开工厂类与TensorBoardX实现类作身份比较，原官方测试尚未启动，不计模型失败或L1/L3通过。真实公共工厂源码会返回TensorBoardX实例，生产实现无需修改。原失败及缺cache-locator的独立归档失败均保留，独占scratch未删除。独立v3改为核验返回实例和实际非空event文件，并提前保存真实加载模块的缓存定位；16149份冻结文件、精确资产/动态库/CLI/原收集复用检查通过，payload SHA51af12c9c731b3fce51ebc6aad1f399a63b7feac5b6169620540efd6747c7094。正常提交Job264126请求1卡，提交时PENDING、无实际Step；原990微步/248global/5份checkpoint及末推理不变，Native263929已过阶段不重跑。L2/L4和整项未通过，A仍43完成/65剩余。

GPTQ首块诊断264055.0（qh06，1×4090）FAILED1:0；完整最后位向量严格复现旧9c9，40个已保存production/replay边界均独立逐字节相同，105文件/13,804,974字节全SHA通过。首错是索引dtype检查：原Candidate自然路径实际int32且position值完整0–29，观察器要求int64；原dtype差异保留，不强转、不放宽浮点容差。cache_position原数组、最终参数/七标志及缓存定位尚未落盘，不能把离线部分恢复冒充完整诊断通过。正常提交Native-onlyJob264143请求1卡，提交时PENDING/无Step；诚实完整加载真实3B两次，只运行embedding/RoPE/第0块并禁止其他层/整模型/LMhead前向，复用Candidate数组不重跑。A仍43完成/65剩余，不授L2/L4。

独立核验264143.0（qh04，1×4090，COMPLETED0:0，44秒Step）：121文件/13,463,411字节全SHA；两次Native真实3B加载、0次整模型前向，原第0块40个已采边界均与保留的264055Candidate数组数值相同，其中37个浮点边界逐字节一致；仅position_ids为Candidateint32/Nativeint64，值相同。Native实际ATen后端为EfficientAttention，自身独立重放全同。此结果排除已采第0块浮点首差，不授整模型L2/L4，旧CandidateFAILED及缺失最终参数/七标志/缓存proof保留。下一Native全序列38阶段观察器Job264168请求1卡、PENDING/Priority；单真实3B加载、两次原30position完整前向都必须严格复现06a9并逐阶段自身全字节一致，不运行Candidate或改数学。

ModernBERT264126.0（qh04，1×4090）FAILED1:0，首错是观察器调用未暴露的torch.cuda.init，原官方测试尚未启动。v5仅使用现有公开set_device0和真实CUDA驻留/UUID探针，并在新独占缓存内核验复制本组停止264126的匹配cfg；其qh04约束仅源于该节点本地缓存。v4多managed分区提交由Slurm拒绝，无Job/Step；保留原回执，后续只单分区申请，不用多分区更新规避提交规则。正常单s1提交Job264166请求1卡、PENDING/Priority，原训练/保存/推理和Native263929已过证据保持。

公开torch.arange默认dtype已单独定位到compat工厂；独立Native24条CPU契约准备及提取的纯元数据分流检查通过，均非Candidate运行或官方验收。本地补丁和32条新回归、KI-COMPAT-027与双语报告已准备，真实CPU/CUDA回归未执行，源补丁未发布。仍43完整/65剩余，诊断、预检、排队和未运行修复均不新增通过。

<a id="gsm8k-paired"></a>

## 训练中四轮 GSM8K 逐题核验

`tests/train/test_train_eval.py::test_train_eval_loop` 复用原生 260806.0 和候选 260840.0，各单张 RTX 4090。核对两侧共 16 份预测和评审文件的归档哈希。每轮按输入及目标配对，四轮使用相同的 10 道题。表中每列均为题数。抽取答案与全文分别按非空字符串精确匹配。

| 步数 | 原生正确 | 候选正确 | 均正确 | 抽取答案相同 | 全文相同 |
|---|---|---|---|---|---|
| 5 | 1 | 3 | 1 | 4 | 0 |
| 10 | 2 | 3 | 1 | 4 | 0 |
| 15 | 3 | 4 | 2 | 2 | 1 |
| 20 | 4 | 3 | 2 | 3 | 1 |

40 对记录中，抽取答案相同 13 对，全文相同 2 对。独立训练未对齐初值和更新，不能据此判定后端精度优劣。维持 L1/L3，未授 L2/L4。

原生和候选归档清单 SHA-256 依次为

- `f8f7c0cfd8df0a748e87fd139f98a3f9c1942c7a495ac6a299eeaa03b715c42b`
- `f84d75772d68bf3839b74e3645fe6c8e6e4c0ba4104e179546f5c2a662eb93b5`

## 训练与评估循环的首批前向受控对照 · 2026-12-23

`tests/train/test_train_eval.py::test_train_eval_loop` · ff512877 · Transformers 4.56.2

两端均使用首批 5 条样本，对照 285820.0 核验 676 份参数张量。291745.0 在候选的 24 次带偏置查询投影中使用 cuBLASLt 13.1。292150.0 在原生的 24 次注意力调用中指定 cuDNN。24 层共 216 处张量的形状、数据类型及内容哈希全部相同。候选后端零回退。

每步使用一张 RTX 4090，均在反向和首次优化器更新前停止。本次仅验证后端选择的影响，默认训练路径和评估输出仍待数值复核，验收计数不变。

| Step | 节点 · 物理卡 | 耗时 | 报告 SHA-256 |
|---|---|---|---|
| 291745.0 | cscg-qh04 · 3 | 00:12:42 | `b6347b2bde8bb69d86eb5f018132420f2d72643fc90416f25d36fbab53ac7ebf` |
| 292150.0 | cscg-qh04 · 0 | 00:00:25 | `39817a7974c61cffceeb70b63c1cd5b4bd17467c0565e49c9c31e72e3cff77cb` |

## 训练评估循环的首层注意力反向回放

原生 292409.0 固定使用 cuDNN，记录首个微批的第一层注意力输入、掩码对应的输出以及上游梯度。候选 292448.0 复用这些输入和已核验的掩码。输出及 Q、K、V 的梯度共四个 BF16 数组，形状均为 5 × 14 × 280 × 64，逐值一致，后端回退为零。两步各用一张 RTX 4090。该结果仅验证固定后端的单层回放。原生受控路径与默认路径的 386 份参数梯度中仍有 218 份不同，完整训练及评估的 L2 仍待验证。

| Step | Host · GPU | Time | Report SHA-256 |
|---|---|---|---|
| 292409.0 | cscg-qh04 · 7 | 00:00:17 | `5cd4d6d96eec9b0dfea423cc3c1ced01941e4ce44cf236906140a56bb70bcb89` |
| 292448.0 | cscg-qh06 · 0 | 00:09:38 | `3fa96daf70792cfb9786b5489af7b27b62c05de04b8f4fe2c169fb4d27133ece` |

## 训练中评测的 20 步复核

[327085.0 的记录](train-eval-327085.json)来自 qh10 的一张 RTX 4090。官方 `test_train_eval_loop` 完成 20 次更新，pytest 通过 1 项，回退为零。原生对照为 260806.0。候选在首次训练时给 24 个查询投影安装了限定形状的 CUDA 实现，其余形状调用原执行函数。前一个版本在第二步递归失败。此次记录到 48 次限定形状调用。

两端都用 BF16、100 条中文 Alpaca 样本和批量 5。第 1、5、10、15、20 步的日志损失及梯度范数符合绝对和相对容差各 0.01。候选首次更新跟踪的 386 个参数张量中有 351 个变化。四个检查点均有适配器、优化器、调度器和训练状态清单。清单不证明跨端优化器状态一致。

逐题核对预测、评审、报告与训练状态，四轮各 10 题，输入和目标相同。第 5、10、15、20 步原生各答对 1、2、3、4 题，候选各答对 0、1、3、2 题。抽取答案有 20 对相同，全文有 5 对相同。四轮重复使用同一组题。训练与评测流程完成，质量差异仍待定位，未增加完整验收计数或性能结论。

[按题配对](train-eval-pairs-327085.json)显示，四轮共 40 对回答中，双方均正确 6 对，均错误 30 对，仅原生正确 4 对。四处分歧涉及三道题，均为两端正常停止。两次触及 512 词元上限的回答来自同一道题，两端在对应轮次均答错。

四个检查点的原生优化器文件各为 580,231,209 字节，候选各为 1,124,701,669 字节。候选首步跟踪到 136,178,560 个 BF16 和 4,399,104 个 FP32 参数元素。按此分布估算，两个矩按参数精度存储需 579,907,072 字节，全部展开为 FP32 需 1,124,621,312 字节。候选的保存实现把 BF16 展开成 FP32 数组，另存类型标记。文件大小符合该差异。仅保留了文件清单，无法据此确认运行时双矩或恢复后状态是否一致。

[前两步更新对照](train-eval-updates-327349.json) 在 qh04 同一张 RTX 4090 上顺序执行 327349.0 和 327349.1，以回调在第二步结束采集。两批输入一致，候选回退为零。损失绝对差分别为 0.000183 和 0.001631。每步的梯度、更新权重、两个优化器矩各比较 140,577,664 项。第一步有 10 个词嵌入梯度超差。第二步有 12 个词嵌入梯度和第一个语言块值投影的 1 个 LoRA B 梯度超差。更新权重和两个矩均在容差内，但零值位置有差异。此诊断不计为完整训练验收。

[词嵌入反向复核](train-eval-embedding-327453.json) 在 qh04 同一张 RTX 4090 上依次执行 327453.0 和 327453.1，仅采集首批裁剪前梯度。首批包含 334 个不同词元，其中 127 个重复出现。两端各自的词嵌入权重梯度与自身上游梯度按词元分组的 FP64 求和比较，299,264 项均在容差内。跨端比较有 10 个权重梯度超差，改用两端分组和比较后同样 10 项超差，其中 2 项对应仅出现一次的词元。更早的嵌入输出梯度中已有 6 个值超差。候选回退为零。

[首批 24 层对照](train-eval-blocks-327528.json) 在 qh09 同一张 RTX 4090 上依次运行 327528.0 和 327528.1，记录 26 个前向输出和对应梯度。嵌入输出一致，首块输出最大绝对差为 0.0078125，第三块输出首次出现 1 个超差值。末端归一化输出的 1,254,400 项中 718,925 项超差。反向传播时，末端归一化和全部 24 个块的输出梯度都在容差内，嵌入输出梯度有 4 项超差。此前独立观测为 6 项，两次计数不同。本次在优化器更新前结束，候选回退为零。

[首层注意力对照](train-eval-sdpa-327733.json) 在 qh09 的 327639.0、327639.1 和 qh04 的 327733.0、327733.1 各用一张 RTX 4090，两组分别复现各端首层查询、键、值及输出。两端输入和补采的 BF16 掩码一致。原生默认输出与指定高效注意力后端逐值一致，候选输出与指定 cuDNN 后端逐值一致。两端输出有 11 个值不同，最大绝对差 0.00048828125，均在容差内。输出相同不能证明运行时选择了哪个内核。候选回退为零，未执行优化器更新。
