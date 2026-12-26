# CUDA L1 · 306867.0

[tests/deploy/test_logprobs.py::test_vllm](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py#L87)

在 cscg-qh10 单张 RTX 4090 上通过官方原例，Slurm 退出码为 0:0。JUnit 通过 1 项，耗时 564.792 秒，无失败或跳过。模型列表、普通生成和流式生成均返回 HTTP 200。

仅限 Jittor 2.0.2 和 vLLM 0.29.0 的私有 eager 配置。[适配记录](https://github.com/JittorEcosystem/jittor-ms-swift/commit/0123e02584de6a71ee4810568775a65210d09428)说明子进程如何加载私有副本。VLLM_USE_FLASHINFER_SAMPLER=0 选择内置采样器。外层看门狗为 810 秒。官方输入、请求参数及测试源码未改。工作进程的 7,615,616,512 个参数均为 cuda:0 上的 Jittor 张量，首次执行取证时回退为零，父进程测试前后回退计数均为零。

只登记接口功能。两种请求都输出 28622，而 123 × 234 的正确值是 28782。原例未断言答案或 logprobs 数值。可选 DeepGEMM 导入时报告缺少 libtorch.so。服务完成关闭，父进程记录子进程退出码为 -15。未确认默认编译模式、数值对齐、性能或整项验收。

Qwen/Qwen2-7B-Instruct · 39693e977abe9d530648468641ad032a02ba93f7

SHA-256

- test_logprobs.py 83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93
- official.xml dec5e994e418d894de3b8ecbe5e498c8731567473b7c04c533534206bb2d2270
- receipt.json d01598390734bc597012621ff285e628c3150934bc6ba98a29a44cf4b808111a
- worker-1158121.json dc0967d9ad03083c579695fdf48fcaa6d2ecb7695ba5c91488343aa8e4ebf38c
- candidate.log 0887a00688c11cae62e6b2ec72fafa457c95525495ec0cbc59f7831d8d281b68
- step 2fcbbff217acfa52f8feae986dfa7f242104978f433dcac0acea3e3e96acd851
- devices.csv ee7d870e7e6d7279f869b670a74d2bbcd9f9290b7ca12526a17cc64757382cff
- archive-status.txt 4926cb603e86783b3b1457ee2ddf52f54594142ed0e391940355a6ae86934970
