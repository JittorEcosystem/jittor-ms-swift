# Llama 3.2 1B · CUDA L1 · 311527.0

[tests/test_align/test_template/test_llm.py::test_llama](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

2026-12-28，cscg-qh10，单张 RTX 4090，Slurm 退出 0:0。JUnit 记录 1 项通过，失败、错误和跳过均为 0。Swift 和 Jinja 两轮的提示 ID 与回复分别相同，第二轮原始等值断言通过。脚本请求的四卡可见范围已限制在分配的单卡。1,235,814,400 个参数均为 cuda:0 上的 Jittor Var，父进程和工作进程均无回退。

[独立配置](https://github.com/JittorEcosystem/jittor-ms-swift/commit/193c434987f986e73cbefa978a36d2a4e488f2d7)使用 Jittor 2.0.2 和 vLLM 0.29.0，采用 eager 单序列执行，关闭异步调度、前缀缓存、融合块元数据和空闲收集优化。与失败的 311348.0 相比，本次关闭 Jittor 自动图重放。工作进程读回开关为 0，两种模板首轮前 8 个位置的逐层输出和 logits 摘要相同。结束时 vLLM 报告引擎进程意外退出并完成清理。

[提示与逐层复核](llama32-prompt-311527.json)覆盖七次 Jittor 运行。每次运行内，两种模板的首轮输入 ID 和采样设置相同。311348.0 与 311527.0 的首轮提示仅第 20 个 ID 不同，1544 和 1591 分别对应 12 月 27 日和 28 日。仅凭这两次运行无法单独判定重放开关的作用。在 311348.0 内，位置 38 首次未计分的前向与 Jinja 对应的 49 处张量摘要全等。保持词元和 KV 槽不变再次计算时，48 处摘要改变，首差为第 0 块的两个返回值，该块注意力摘要仍相同。原生作业未保留提示轨迹。

仅记录此配置的功能通过。此前 253777.0 为独立原生记录。本次未验收跨引擎数值或性能。

LLM-Research/Llama-3.2-1B-Instruct

SHA-256

- test_llm.py 4c12e194ea80fff13ba45d69593945917b0b4521526e082832488ba0fe036327
- model.safetensors 1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f
- junit.xml f727bfbd90480a048fe4b6de48950667e47f09c64109c496a377c7c7aa6704c2
- receipt.json 45901163c2ad8a8ce247ad6a3413afa5be25da8ec48bb4b46ced76a83b8c6291
- worker-evidence.json f5a1fae1a9a805cfefb79194c5558aa358bf5282ee85fd91b9443afca74a75f7
- input-trace.jsonl c5160abc18d660bad21ba35e201349abf279c2834c596fe056b548bf33869843
- response-trace.jsonl 09c2a47e9c6d13724fd30ef2b116fe101f1a77b5cb238a3a69a15732a1481fdb
- prefix.jsonl b5d4e8defcad018e8502807b07f1272206a12c63586174b225352a16294339ec

## CUDA v2 模板一致性

[两端记录](llama32-pair-311527.json)各使用一张 RTX 4090。原生 253777.0 在 qh04 使用 PyTorch 2.8 和 vLLM 0.11，采样峰值 22,560 MiB。历史文件将两处导入和日志初始化放在全局，两个测试相关函数的语法树与固定版一致。两个独立 JUnit 均通过各自引擎内的第二轮等值断言。候选 311527.0 两种模板均先问候，随后说明无法直接查看图片，符合纯文本输入。仅计上述限定配置一次，复用已有 L1。原生未保存提示和回复轨迹，无法比较跨端文本。原例没有浮点输出比较、训练或性能要求，不计模型 L2、L3 或 L4。
