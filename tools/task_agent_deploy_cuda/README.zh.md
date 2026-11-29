# 单卡 CUDA Agent 服务部署

复现入口使用 MS-Swift 固定提交
`ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 Agent 部署示例和
官方 `Qwen/Qwen2.5-7B-Instruct` 模型本地快照。服务仅监听本机回环地址，
验收产物写到检出目录之外。

先在安装 PyTorch、CUDA 版 vLLM、OpenAI Python 客户端及固定 Swift
依赖的环境运行原生基线，再在安装实验性 vLLM worker 和运行时守卫的
Jittor CUDA 环境运行候选。

```bash
tools/task_agent_deploy_cuda/run.sh native "$SWIFT_SOURCE" "$MODEL_PATH" "$RESULTS/native"
tools/task_agent_deploy_cuda/run.sh jittor "$SWIFT_SOURCE" "$MODEL_PATH" "$RESULTS/jittor"
python tools/task_agent_deploy_cuda/compare.py "$RESULTS/native/roundtrip.json" "$RESULTS/jittor/roundtrip.json"
```

启动前通过 `CUDA_VISIBLE_DEVICES` 选择一张已分配的 GPU。可通过第五个
参数修改本地 HTTP 端口。候选使用 eager 执行、Triton attention 和
固定 KV 缓存预算，模型、Hermes 模板和上下文上限沿用官方脚本。

两次运行均检查模型发现，以及流式和非流式的两轮工具调用。
Jittor 候选还会记录每次请求的 GPU worker、参数设备和回退计数。
产物包括 API 响应、运行时版本、显存采样和候选的逐请求 worker 记录。
