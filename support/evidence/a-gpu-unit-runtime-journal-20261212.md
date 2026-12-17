# A组本轮 GPU 实验与采集范围更正

责任范围仍为A146；完整CUDA42、剩余66。本轮诊断不增加完整节点或L2/L4通过计数。旧失败与原始日志保留，原断言、比较器和容差未改。[机器回执](a-gpu-unit-runtime-journal-20261212.json)。

**已定位的首错在任务采集器。** 包装`model.generate`时未保留函数签名，Swift因此无法识别`use_model_defaults`，没有传原流程本应传入的`False`。固定Transformers4.56.2的真实准备函数在登录节点复现：原签名→greedy；丢失签名→模型默认采样，temperature0.6；`functools.wraps`保留签名→greedy。未加载模型、未初始化CUDA。之前在prepare之前观察到`do_sample=False`不能证明最终生效模式。[根因和范围](a-generate-signature-scope-correction-20261212.json)。

| 用例／阶段 | 实际Step | 卡数 | 真实结果与适用范围 |
|---|---|---|---|
| Guard原303-token L2 | 256940.0 | 1 | 310个独立参数与checkpoint逐值一致，311份存储含共享embedding/head；103516/151936logits超原0.01/0.01，最大差0.375，与旧Jittor数组相同，FAIL／21:0。该独立rawforward不涉及generate签名，既有L1/L4复用。 |
| Qwen3带包装的Native内控 | 257115.0 | 1 | 两个独立进程的四次序列、配置和状态一致，采10/66/10/66向量；但两者均受签名问题影响，**不能称原greedy路径保真通过**。 |
| Qwen3逐步观察／无逐步观察控制 | 257115.0／257191.0 | 各1 | 两者同样在Swift/Jinja响应断言失败，四次生成序列相同；由于两者都丢失签名，不能据此判断生产原greedy路径回归。399参数与Native一致仍是有效checkpoint身份检查。 |
| 并列索引／窄转换小探针 | 257226.0 | 1 | 12项均通过、fallback0。实际模型未采到argmax，结合已确认的签名／配置根因与采样路径一致。Job仍为FAILED／1:0，不改记通过，不认定argmax缺陷。 |
| 更正后复测快照 | Job257281 | 申请1 | 保留原签名，要求原Swift自动传False并核验最终greedy；复用真正裸Native253416.0，只采缺失全量数值参考，在固定入口内先归档再进入Jittor。尚未验收。 |

唯一RoPEbuffer差异为64个float32CUDA值中1个相差1ULP／2.91e-11，在既有F32容差内，不是已证明的整模型根因。旧BF16表示哈希不能替代实际FP32选词值检查，现未声称两者相同。

旧82-token独立重放也改写了generate签名且额外添加StopAfterTarget83；其模型调用上下文不能直接冒认原greedy路径。既有冻结输入、RMSNorm／SiLU算子结果在其真实输入与配置范围内保留，没有授予原例L2。约44MiBNative临时参考的外部CPU归档未在分配结束前启动，未生成归档Step，全量数组未落盘；完整摘要与首差数组保留。更正后的固定入口会在Native成功后立即归档。

Guard旧首算子观察器能逐字节复现各自原rawlogits。首输入RMSNorm的310272值与独立FP64双阶段BF16RNE完全相同，Q/K/V投影及QNorm相同；最早KNorm差3个BF16值，最大0.015625、相对L2约2.38e-6。它不证明整模型通过，不为复制Native舍入改RMSNorm。

源码[fa1a497](https://github.com/King-Wood-Shen/jittor/commit/fa1a497cc6709e6e01aa18bab336334f645addde)的12项定向SiLU与冻结算子验证仍有效；独立输入正确性不依赖它来自何种生成模式。广域Core门禁未全过，源码main未合并，默认安装／整库未认证。已验的裸原例Native253416.0／Jittor253434.0（Core20a）继续按原范围复用，不从有缺陷的采集器推导新生产支持或回归。
