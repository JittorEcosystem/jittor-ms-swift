# Qwen2 单卡部署验证

仅供隔离的 Jittor CUDA 验证使用。没有注册全局钩子。保留官方测试、输入、权重、采样设置和断言。该配置只验证 eager 执行，不能据此声明默认编译模式通过。

1. 将 ff512877 的 swift 与 tests 导出到私有目录。只对部署数据集用例，在导出目录应用 `patch -p4 < /path/to/dataset.patch`。此补丁要求 Python 3.10 以上，接收仅限关键字的来源元数据并保持请求体不变。
2. 在已配置 Jittor shim 的独立环境中设置 `JITTOR_TORCH_SHIM=1`。设置 `ASTRA3_MODEL` 指向已核验的 Qwen2-7B-Instruct 快照，`B_EVIDENCE` 指向本次作业独占的证据目录。
3. 运行 `python prepare.py SOURCE_VLLM SCRATCH/vllm LAZY_CACHING_PY`。三个参数依次是固定版 vLLM 0.29 包目录、尚未创建的临时副本和已有的延迟加载 GraphPickler 的 caching.py 兼容文件。入口校验输入摘要。在该进程和子进程中将 SCRATCH 放在原 vLLM 包所在目录之前，保留 shim 优先级。
4. 核对原始 JUnit、Slurm 数字 Step、单卡可见性、模型设备、父进程及工作进程回退。工作进程文件记录首次执行时的参数和设备。记录本身不能证明请求已完成。千条数据集另核对 1000 个响应。
