# CUDA L1 · 306856.0

[tests/deploy/test_logprobs.py::test_vllm_origin](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py#L99)

在 cscg-qh04 单张 RTX 4090 上通过官方原例，Slurm 退出码为 0:0。JUnit 通过 1 项，耗时 613.032 秒，无失败或跳过。模型列表、普通生成和流式生成均返回 HTTP 200。

仅限 Jittor 2.0.2 和 vLLM 0.29.0 的私有 eager 配置。[适配记录](https://github.com/JittorEcosystem/jittor-ms-swift/commit/0123e02584de6a71ee4810568775a65210d09428)说明子进程如何加载私有副本。VLLM_USE_FLASHINFER_SAMPLER=0 选择内置采样器。外层看门狗为 810 秒。官方输入、请求参数及测试源码未改。工作进程的 7,615,616,512 个参数均为 cuda:0 上的 Jittor 张量，首次执行取证时回退为零，父进程测试前后回退计数均为零。

只登记接口功能。两种请求都输出 28622，而 123 × 234 的正确值是 28782。原例未断言答案或 logprobs 数值。服务收到关闭请求后强制停止引擎，日志中有 EngineDeadError 和信号量清理告警。未确认默认编译模式、数值对齐、性能或整项验收。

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
