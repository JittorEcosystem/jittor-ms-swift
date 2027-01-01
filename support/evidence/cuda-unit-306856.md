# CUDA L1 · 306856.0

[tests/deploy/test_logprobs.py::test_vllm_origin](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py#L99)

在 cscg-qh04 单张 RTX 4090 上通过官方原例，Slurm 退出码为 0:0。JUnit 通过 1 项，耗时 613.032 秒，无失败或跳过。模型列表、普通生成和流式生成均返回 HTTP 200。

仅限 Jittor 2.0.2 和 vLLM 0.29.0 的私有 eager 配置。[适配记录](https://github.com/JittorEcosystem/jittor-ms-swift/commit/0123e02584de6a71ee4810568775a65210d09428)说明子进程如何加载私有副本。VLLM_USE_FLASHINFER_SAMPLER=0 选择内置采样器。外层看门狗为 810 秒。官方输入、请求参数及测试源码未改。工作进程的 7,615,616,512 个参数均为 cuda:0 上的 Jittor 张量，首次执行取证时回退为零，父进程测试前后回退计数均为零。

只登记接口功能。两种请求都输出 28622，而 123 × 234 的正确值是 28782。原例未断言答案或 logprobs 数值。服务收到关闭请求后强制停止引擎，日志中有 EngineDeadError 和信号量清理告警。未确认默认编译模式、数值对齐、性能或整项验收。

作业日志记录了运行时归档校验通过。归档中的工作进程每次进入 `execute_model` 都检查 `backend_fallback` 为 `error` 且回退计数为零，检查失败会抛出异常。参数报告只写一次，未采集工作进程退出时的回退计数。

274249.0 和 306856.0 的两次 HTTP 响应和答案输出均早于关闭触发，强制终止引擎后才出现引擎错误。客户端请求每个位置的前五候选概率，但未打印该字段，无法从日志确认其内容。

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_logprobs.py 83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93
- official.xml 04290ebb0418edd7d2392266065f1595efaa7cd25e3d7b390ed4f65667bfabb5
- receipt.json c1f28fd199a404a81b476bda14af477909f6e4bf56daa6741ad11796ddfcddae
- worker-2386578.json d6a152da12cdcde89b48bb692828f5079a2011d28a28ca14c16fd696a05f94d4
- candidate.log 4ca19edd58e42975ba37095f76856d86401ee015c2d4dc754b1ef8ff0ad2461d
- step ca24b1bcb0a66393420c8703b1a808c048ee66c96447d725e91e805a00995a93
- devices.csv 5b75e280b6eedb4bf1727ce9b12f9751a6d65fc87044a92f9a94fcbee5c2916e
- archive-status.txt 617089d969652bffac151c9c7a5494e2acd2929ee91aded462e876116ba61d65
- overlay-89.tar.zst `8fc209d83e97ceb737a507f22554a22297527248a43f0c30bc017149ed495eef`
- overlay/vllm/v1/worker/gpu_worker.py `f8ce441d277fd527fe6f5bb93677c8b14e9f74b1ca684b276e576f7516700545`

[直启补采](deploy-probabilities-326423.json)复用原例的服务命令与客户端，仅启用概率打印。原生 326422.0 和候选 326423.0 各用一张 RTX 4090。普通和流式请求各返回 21 个位置，含结束词元。两端各自与 Swift 部署的 274132.0、306867.0 对应记录逐项一致。跨端 42 个所选词元相同，前五候选顺序有 4 处不同。两个服务进程均退出 0，候选父进程前后和工作进程首次执行时回退计数为零，退出时工作进程计数未采集。补采未重跑官方 pytest。

[全词表对照](deploy-logits-326890.json)使用 eager 执行、Triton 注意力和内置采样，原生 326587.0 与候选 326890.0 在 qh04 各用一张 RTX 4090。200 个同名参数和缓冲区的形状、类型、设备及 FP32 展开摘要一致。候选在 28 层中每层少列出 4 个缩放缓冲区，影响待查。两端各采集 45 行，从零起算的第 1–21 和 23–43 行对应两次请求。重算前五名对数概率与各自客户端的最大误差均小于 0.000002。跨端 6,386,688 个分数中有 3,616,935 个超过 0.01 + 0.01 × 原生值绝对值，最大绝对差为 0.625，数值验收未通过。

[预填充逐层记录](deploy-prefill-327147.json)来自原生 327099.0 和候选 327147.0，各实配一张 RTX 4090。两次请求各核对 68 处，分数分别复现各自历史记录的第 1、23 行（从零计）。词元、位置、嵌入和首层归一化结果一致。第一处差异是合并的 QKV 投影。两次输出形状为 27 × 4,608 和 11 × 4,608，按上文阈值分别有 34 和 7 个值超差，最大绝对差均为 0.5。两端服务退出码为零，候选父进程前后回退计数为零。记录用于定位，未增加通过数。

[QKV 算法复核](deploy-prefill-gemm-327310.json)仅复用已核验的首层权重、偏置和归一化输入。327260.0 在 qh17 单卡上用默认 BF16 线性层逐值复现了两次原生投影。七种计算路径均未复现候选。327310.0 在 qh06 单卡上以 8 MiB 工作区和最多八个候选算法复核 cuBLASLt。算法 21、规约方式 4 在 27 行输入分成 8 段、11 行输入分成 9 段时分别逐值复现两次候选投影。相对原生仍有 34 和 7 个值超差。复现输出不能唯一确定历史算法，也不说明后续层已对齐。
