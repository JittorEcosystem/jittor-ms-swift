# Audio 与 LLM 原完整 AWQ CUDA 验收

固定 MS-Swift 4.5.2 / `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的两条完整原函数在记录的私有后端配置下通过。独立原生结果复用；候选 Job、数字 Step 及原 pytest 均成功，实际各用 qh10 单张 RTX 4090，fallback=0。

| 精确节点 | 原生 Step（复用） | 候选 Step | 原长度 / 校准 | 层 / AWQ 线性层 | 完整保存张量 | Step 耗时 / 采样峰值 |
|---|---|---|---|---|---|---|
| `tests/export/test_quant.py::test_audio_quant` | `252415.8` | `253352.2` | 8192 / 256，batch=1，FP16 | 32 / 224 | 1324 | 16分15秒 / 5216 MiB |
| `tests/export/test_quant.py::test_llm_quant` | `252218.0` | `253362.1` | 32768 / 256，batch=1，FP16 | 28 / 196 | 731 | 32分 / 7834 MiB |

Audio保留原Qwen2-Audio-7B-Instruct与ASR validation；256条音频字节、编码token及顺序与原生逐项一致，32层共704次CUDA注意力及47584次CUDA伪量化。原例为token校准分支，audio_tower调用0，不认证音频塔数值或生成。LLM保留原Qwen2-7B-Instruct、固定中英文Alpaca文件与seed/data_seed=42，28层共616次CUDA注意力及53396次CUDA伪量化。精确模型分片逐文件SHA双端一致。

原AWQ4bit/GEMM/group128/zero_point及全部scale/clip搜索不变。原HF写盘成功；独立safetensors重载核对所有键、shape、dtype、逐张量SHA与各自写盘前状态完全一致，scale有限且为正。跨后端仅Audio556/1324、LLM89/731张量SHA相同，其余差异保留。原函数只调用export_main，没有生成质量或跨后端数值断言，因此只新增原GPU导出功能L1，不授予数值/质量L2。L3不适用；L4无原例或明确要求的性能阈值，时间和显存只作调度依据。

配置边界：真实Transformers4.51.1/AutoAWQ0.2.9；私有Swift/AutoAWQ的CPU暂存、逐层CUDA、内层禁用缓存、校准批次参数对齐及经证明纯因果掩码的等价SDPA。Audio采用真实Qwen2Audio根模型、AutoProcessor和语言解码层适配，配固定真实音频依赖。D核心冻结38696f73与记录的父补丁，复用已验证pow类型规则、构造器拥有参数dtype及e8004ca7真实storage基址协议。HF完整性与共享权重检查保留，不认证未经适配的上游栈或仓库默认pin。

旧OOM、FP32漂移、缺依赖与保存失败保留为失败。LLM写盘前NAS恢复快照保留；Audio额外快照只在Job独占临时盘保留到成功校验，随后正常清理，SHA与恢复位置回执持久。原始大资产、日志和完整张量清单不入仓库。Audio旧观察器attention_calls=0字段未递增，权威实际计数为per_layer_attention的32×22=704，原件未改。

[结构化证据](d-awq-original-cuda-20261210.json)记录实际设备、Step、资产SHA、输入身份、保存验证及边界。D当前25条中20适用GPU，16项完成适用原范围验收，VLM、Reward原32768冻结500、MiniMind2与Qwen1.5仍有缺项；5项CPU-only不补测。
