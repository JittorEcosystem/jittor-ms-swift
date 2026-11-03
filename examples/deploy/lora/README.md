# LoRA 服务部署

此示例通过 ms-swift 的公开部署入口加载命名 LoRA，并提供兼容 OpenAI 的 HTTP 服务。为验证 Jittor CUDA 路径，服务选择 Swift Transformers 后端；vLLM 等外部推理引擎不经过 Jittor shim，不能用来声明 Jittor 服务通过。

模型与 adapter 由调用方提供，不随示例复制或下载。设置 `CUDA20_MODEL_PATH`、`CUDA20_ADAPTER_NAME` 和 `CUDA20_ADAPTER_PATH` 后运行 `server.sh`。默认只监听 `127.0.0.1:18020`。`client.py` 使用 Swift 官方 `InferClient` 向 `/v1/chat/completions` 发真实请求。

服务启动默认使用 `python3`，也可通过 `CUDA20_PYTHON` 指向已安装 Jittor shim 的 Python 环境。

`CUDA20_MODEL_TYPE` 默认是 `llama`，用于小型本地配置文件可能匹配多个 Swift 注册架构的情况。部署其他架构时应显式设置。

`CUDA20_TEMPLATE` 默认是 `llama`，用于 Swift 无法仅根据小型本地配置判定聊天模板的情况。部署其他架构时应显式设置。

`prepare_requests.py`、`direct_infer.py` 和 `compare_serving.py` 是固定输入验证助手：可分别记录直接推理、无 adapter 基线与 HTTP 输出，核对 HTTP 选择的 adapter、输出对应关系、LoRA 权重非零及 Jittor fallback 增量为零。它们不执行 LoRA 训练。
