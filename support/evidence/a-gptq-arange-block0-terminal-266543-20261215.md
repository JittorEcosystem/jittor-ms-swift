# A 组 GPTQ：arange 修复后的真实 block0 重放

266543.0 在 qh04 使用1张 RTX4090，11分34秒，COMPLETED 0:0；108份原件共13873163字节全部大小/SHA独立核验。相同C9基线加已发布arange三文件修复，源码对应06e77be，旧输入、原float16和默认SDPA不变。

完整原整向量SHA严格保持9c9da5bea318ce71ea2b350dbb04d2a78432b22978bc306c35b5a24f53c4a17b；原生成路径仅执行一次作诊断保真门槛。真实引擎block0各边界自身重放逐字节一致；复用Native264143.0后40个边界逐字节一致，无新增Native GPU重跑。position_ids/cache_position现为原契约要求的int64，数值0–29；没有放宽旧断言。

实际33份block0字段、七份QuantLinear标志、前后注册对象身份以及真实加载core/jit_utils ELF SHA已补齐。记录冷缓存身份，不声称跨作业命中。含加载峰值分配2151717376字节、保留2311061504字节仅用于后续排程，不授L4。无模型下载或checkpoint；fallback0。

旧264055.0仍保留FAILED，不改写。原GPTQ整模型L2旧失败不因block0一致而通过；A组仍GPU43完整/65剩余、CPU14/22完整。下一项只补现成38层方案的Candidate缺项，复用Native264168.0；两次同端全层需逐字节一致才比较首差层。[独立机器审计](a-gptq-arange-block0-terminal-266543-20261215.json)。
