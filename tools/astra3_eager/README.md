# Qwen2 单卡部署验证

仅供隔离的 Jittor CUDA 验证使用。没有注册全局钩子。保留官方测试、输入、权重、采样设置和断言。该配置只验证 eager 执行，不能据此声明默认编译模式通过。

1. 将 ff512877 的 swift 与 tests 导出到私有目录。只对部署数据集用例，在导出目录应用 `patch -p4 < /path/to/dataset.patch`。此补丁要求 Python 3.10 以上，接收仅限关键字的来源元数据并保持请求体不变。
2. 在已配置 Jittor shim 的独立环境中设置 `JITTOR_TORCH_SHIM=1`。设置 `ASTRA3_MODEL` 指向已核验的 Qwen2-7B-Instruct 快照，`B_EVIDENCE` 指向本次作业独占的证据目录。
3. 运行 `python prepare.py SOURCE_VLLM SCRATCH/vllm LAZY_CACHING_PY`。三个参数依次是固定版 vLLM 0.29 包目录、尚未创建的临时副本和已有的延迟加载 GraphPickler 的 caching.py 兼容文件。入口校验输入摘要。在该进程和子进程中将 SCRATCH 放在原 vLLM 包所在目录之前，保留 shim 优先级。
4. 核对原始 JUnit、Slurm 数字 Step、单卡可见性、模型设备、父进程及工作进程回退。工作进程文件记录首次执行时的参数和设备。记录本身不能证明请求已完成。千条数据集另核对 1000 个响应。

### 子进程离线验证

306568.0 的父进程已加载私有 vLLM，但 Jittor shim 重写了子进程的 PYTHONPATH。原始 API 服务通过 python -m 启动，重新选到了共享 vLLM，实际 eager 为 false。仅在该配置的独立工作目录建立 vllm 符号链接，目标是 EAGER_ROOT/vllm。对 306567.0 中 FlashInfer 依赖的 torch.torch_version 缺失，设置 VLLM_USE_FLASHINFER_SAMPLER=0 选用内置采样实现。请求的采样参数不变，不推定两个实现输出一致。

无卡时在同一工作目录、同一解释器环境下，把 child.py 所在目录追加到 PYTHONPATH 并执行 python -P -B /path/to/child.py。检查父进程与 python -m 子进程的实际模块路径、采样器选择及 API 服务导入。该检查不代表服务已在 GPU 上完成推理。
