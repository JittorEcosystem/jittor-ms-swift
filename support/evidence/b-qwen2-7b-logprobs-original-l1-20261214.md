# Qwen2-7B 原生 PT logprobs 原例 L1

固定 MS-Swift 4.5.2 `ff512877` 的 `tests/deploy/test_logprobs.py::test_pt` 在候选 Step `263404.0` 通过，qh04 / 1 张 RTX 4090，JUnit 1 passed、0 failed、0 skipped，父进程 fallback 计数为 0。[验收回执](b-qwen2-7b-logprobs-original-l1-20261214.json)；原 JUnit 按 SHA256 核验，仓外保留。

原模型 `Qwen/Qwen2-7B-Instruct` 的四分片按官方 SHA256、索引和 safetensors 头核验，固定 revision `39693e977abe9d530648468641ad032a02ba93f7`；原私有配置保留。官方源码 SHA256 `83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93`，原函数、输入和断言不变。非流式及流式两次 `123*234=?` 请求均 HTTP 200，服务端统计 2 样本、54 输入 token、42 生成 token，并返回原请求的 logprobs。原 seed42、max_tokens256、temperature0.8、top_logprobs5 保留；流式仍 top_k20/top_p0.8。端口监听进程经亲缘核对属于原部署子进程。

执行树 `a9a198b57c6fcdbe209cab7eb09eb49950c89a52`，实际核心 SHA256 `d5cbeeb86d51ed359501e2eefd6b598291c703e8860ffde6762293968c0497af`，Transformers 5.13.0 / candidate Torch 2.0.2。父子进程分别通过相同实际 GPU 核心的严格 FA2 ABI 检查，并使用独立不可覆盖的加载回执。它是限定集成树验证，不认证当前默认安装或发布该核心快照。

Step 297 秒，pytest 271.936 秒；6 CPU / 96 GiB 主机内存。实测主机 cgroup 峰值 46,094,168,064 B，约 2 秒采样观察 GPU 占用最高 15,483 MiB；后者不是 allocator 峰值，也不授 L4。`263404.1` 仅监控同一张已分配 GPU，整 Job 仍 1 GPU。

保留 `263362.0` 的 32 GiB 主机 OOM 及 `263390.0` 的父子加载回执路径冲突；仅修资源预算及私有回执归属，未改模型、数学、输入或官方断言。原例不额外断言算术答案正确或强化逐 token logprob 完整性。完整精确 7B Native 数值对照及 L2 仍缺，L3/L4 和完整用例不增加。仅候选 CUDA L1 +1。

部署子进程日志确认 fallback 策略为 `error`，原两次请求成功；其退出时计数未单独采集，不将父进程计数冒充子进程实测。

Native 原例 `263594.0` 已在 qh06 / 1 张 RTX 4090 通过：JUnit 1 passed、0 failed、0 skipped，pytest 55.281 秒。真实 PyTorch 2.13.0+cu130、CUDA 张量预检及执行前后无 Jittor 均已核证，原模型、revision、配置、输入和断言保留。保留 `263492.0` 的 pytest-timeout 缺失失败；补测只复用已缓存 2.3.1 wheel，并先在登录节点完成原节点收集。

复用候选 `263404.0` 与 Native 原日志离线比较：非流式和流式各 21 个已打印 token，token、bytes、top-5 顺序均一致；合计 252 个已打印 logprob 数值全部满足 `.01/.01`，两条最大绝对误差分别为 `9.5367431640625e-7`、`3.814697265625e-6`。只核证原客户端实际打印的 API 数值；原始全词表 logits 和实际加载参数值见证仍缺，完整整模型 L2、默认安装及完整用例仍待验收。已有候选 L1 复用，全部支持计数不变。
