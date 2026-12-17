# VLM 原完整 AWQ CUDA 验收

固定 MS-Swift 4.5.2 / `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 `tests/export/test_quant.py::test_vlm_quant`，在记录的私有后端配置下完成完整原导出功能。Native `252219.0` 复用；候选 `253454.0`、Job 和原 pytest 均成功，fallback=0。

保留原 Qwen2-VL-7B-Instruct、FP16、长度32768、256条COCO validation校准、batch=1及seed/data_seed=42。实际原校准块为`[3,32768,3584]`，256张图片字节及顺序与原生逐项相同，模型5个分片完整SHA和固定revision相同。保留AWQ4bit/GEMM/group128/zero_point及全部scale/clip搜索，28层各66次真实CUDA注意力，共1848次；53396次CUDA伪量化与原生计数相同，196个AWQ线性层完成打包。

原HF写盘成功，独立safetensors重载验证1122个保存状态的全部键、shape、dtype及逐张量SHA与候选写盘前状态一致。跨后端478/1122项张量SHA相同，644项不同，差异保留。原函数只调用export_main，无生成质量或跨后端逐值断言：本项新增CUDA L1导出功能，不授予数值/质量L2；L3不适用，L4无原例或明确要求的性能阈值。

实际候选使用qh06物理GPU7、逻辑cuda:0的单张RTX4090，UUID `GPU-6fd1a026-ac64-eea5-bf24-8f267ef29efa`。数字Step耗时82分58秒，进程采样峰值14680MiB；两者仅作调度证据。batch中nvidia-smi的索引0是可见设备索引，物理分配以实际Step的SLURM_STEP_GPUS=7为准。

配置边界：真实Transformers4.51.1/AutoAWQ0.2.9，私有Swift/AutoAWQ的CPU暂存、逐层CUDA、内层禁用缓存、校准批次与mrope对应关系，以及已证明纯因果掩码的等价SDPA；不认证默认pin或未适配上游栈。D核心冻结38696f73与记录的父补丁，复用已验证pow类型规则、构造器拥有参数dtype及e8004ca7真实storage基址协议，保留HF完整性/共享权重检查。原完整首层`253398.0`门禁复用；旧完整`253398.1`遭外层等待窗口提前清理而取消，保留为失败，仅补失败的完整阶段。

写盘前6.45GiB恢复快照在Job独占临时盘保留至原保存和全部状态验证成功，之后正常清理，逐张量SHA及回执持久。历史精确资产记录中继承的NF4节点与显存估算字段不作为AWQ验收或资源依据；本项依据真实AWQ运行证据。[结构化证据](d-vlm-awq-original-cuda-20261210.json)记录实际Step、设备、输入身份、计算计数和保存校验SHA，原始大资产及完整日志仓外保留。

D当前25条追踪标识中20项适用GPU，17项已完成适用验收，Reward原32768冻结500、MiniMind2与Qwen1.5的L2继续；5项CPU-only不补测。
