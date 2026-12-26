# LoRA 应用启动与关闭

[tests/app/test_app.py::test_lora](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/app/test_app.py)

两端各用一张 RTX 4090，加载 swift/test_lora 和 Qwen/Qwen2.5-7B-Instruct。四片权重哈希一致。Jittor 部署子进程在启动时装入离线资源解析器。原例和断言保持不变。测试插件让 Gradio 非阻塞启动，实测页面就绪后关闭服务。

两端 /v1/models 和页面均返回 HTTP 200。两端页面均为 70,167 字节。两端 JUnit 均通过 1 项，无跳过。L1 仅覆盖服务启动、就绪与关闭。原例未发送生成请求，L2、L3、L4 不适用。

Jittor 2.0.2（f6cb73465）在 cuda:0 加载模型。首次进程在启动前重建 jit_utils 后退出，同一 Step 内重启并通过，总耗时 593 秒。

| CUDA | Step | Host | JUnit SHA256 |
|---|---|---|---|
| PyTorch | `248965.0` | cscg-qh04 | `aa02eaa0d7d5b65cf1cb22ff4e0b1ad80adfdf869bec7fddc73e16d7a1b5a927` |
| Jittor | `306572.0` | cscg-qh11 | `176498817540f614985f9ed86a1bd9694831c4255e93fa3fb231cb4ed6ca74ca` |

`test_app.py` SHA256 `61daf6d7b36250ada10c29a6809978727fd9dfcce1b2750bee38f4f5a8094477`
