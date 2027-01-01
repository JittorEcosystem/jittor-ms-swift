# Transformers 批量部署 · CUDA L1

[tests/deploy/test_dataset.py::test_pt](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py#L44)

[原生 318977.0](transformers-dataset-318977.json) 与 [Jittor 325739.0](cuda-unit-325739.json) 各在单张 RTX 4090 上通过一项官方 pytest。两端均打印 1000，1000 次生成请求均返回 HTTP 200，每条响应均含候选项。原例检查到响应数量为止。

两端使用相同的 Qwen2-7B-Instruct BF16 权重、Transformers 5.13.0 和既有的 dataset 路由适配。测试源码、输入和请求参数保持不变。温度 0.8，种子 42，最多生成 256 个词元。候选 319106.0 在 55 分钟限制内完成 446 条。本次 Slurm 时限为 150 分钟，使用独立缓存。在 qh08 上运行 4809 秒，显存采样峰值 15557 MiB。Jittor 2.0.2 父进程测试前后及服务进程启动和第 1000 条响应时均记录零回退。服务完成关闭，随后资源跟踪器报告一个待清理的信号量。

按请求顺序比对首候选文本摘要。两端均为空或缺失 477 条，仅原生为空 37 条，仅候选为空 46 条。两端均非空时 9 条相同、431 条不同。候选 523 条空文本均生成一个词元并以 stop 结束，未记录词元 ID。其余 477 条中 464 条以 stop 结束，13 条达到长度上限。仅验收原例的批量部署功能，未评价文本质量、跨端数值一致性或性能。
