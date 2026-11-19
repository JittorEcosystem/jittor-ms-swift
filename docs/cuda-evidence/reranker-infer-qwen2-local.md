# Reranker inference: bounded local Qwen2 CUDA result / 重排序推理：本地 Qwen2 CUDA 限定结果

This is a supplemental result for [`examples/infer/demo_reranker.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py). It does **not** validate the original Qwen3 or Qwen3-VL model configurations. The [official support row](../support.md#examples-infer-demo-reranker-py) remains unverified for those configurations.

本文是 [`examples/infer/demo_reranker.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py) 的补充限定结果，**不**代表原 Qwen3 或 Qwen3-VL 模型配置通过。[正式支持行](../support.md#examples-infer-demo-reranker-py)对这些原配置仍为未验证。

| Item / 项目 | Verified scope / 已核实范围 |
|---|---|
| Device / 设备 | NVIDIA RTX 4090, one CUDA GPU; direct inference and the HTTP service used CUDA; fallback count 0 before and after. / 单卡 CUDA，直接推理与 HTTP 服务均使用 CUDA，fallback 前后均为 0。 |
| Configuration / 配置 | Local Qwen2 sequence-classification reranker checkpoint, one-label 896-wide score head, two fixed candidate inputs. Swift `ff512877`, Jittor and compat `507742d`, integration `fc5bc2c`, Transformers 4.56.2. The model checkpoint is local and is not distributed here. / 本地 Qwen2 序列分类重排序 checkpoint、单标签 896 维评分头、两个固定候选输入；模型文件未随本页发布。 |
| L1 | Passed: finite, rankable two-item scores on CUDA; zero fallback. / 通过：CUDA 上两个分数有限且可排序，零 fallback。 |
| L2 | Passed against an independent native PyTorch 2.11.0 CPU process using the same captured token IDs and attention masks. Qwen2 CUDA batch scores were 0.5442510843 and 0.5354143977; reference scores were 0.5442512631 and 0.5354142785. Maximum absolute difference 1.79e-7, below the frozen 5e-4 tolerance; batch/singleton consistency also passed. / 与独立原生 PyTorch CPU 进程用同一组 token IDs 和 mask 对照通过；最大绝对差 1.79e-7，低于原定 5e-4 容差，批量/单条一致性也通过。 |
| L3 | Not applicable: inference only; no optimizer or checkpoint transition. / 不适用：仅推理，无优化器或断点状态转换。 |
| L4 | Passed on the adapted Swift TransformersEngine and loopback deployment workflow: eight successful non-streaming responses across four two-request pairs; the server recorded four batches of size two. The measured direct batch median was 0.0625 s and HTTP pair median 0.0720 s, with peak compute-process GPU memory 2462 MiB. These measurements do not establish server scheduling concurrency or model quality. / 适配后的 Swift TransformersEngine 与本地部署流程通过：四组双请求得到八个成功的非流式响应，服务端记录四次二项批量；测量值不证明服务端并发调度或模型语义质量。 |
| Strict result / 严格结果 | One task-scoped pytest passed; zero failures, zero skips, process exit 0. The source and model identities, JUnit, server receipt, independent reference, CUDA observation and cache postflight were checked against the retained originals. / 任务局部 pytest 1 通过、0 失败、0 跳过、进程退出 0；源码与模型身份、JUnit、服务回执、独立参考、CUDA 观测及缓存后检均已与仓外原件核对。 |

The actual test used a task-scoped pytest runner. Its full command and private fixture are not published, so this page is an audited result summary rather than a repository-runnable reproduction. Earlier failed attempts remain retained privately. The original Qwen3-Reranker-4B and Qwen3-VL-Reranker-2B weights were unavailable and were not tested. No whole-recipe or current default installed-stack claim is made.

实际测试使用任务局部 pytest 运行器；完整命令与私有 fixture 未公开，因此本页是已核对的结果摘要，尚非可从仓库直接运行的复现入口。此前失败原件继续仓外留存。原 Qwen3-Reranker-4B 与 Qwen3-VL-Reranker-2B 权重未取得、未测试；不宣称整套原配方或当前默认安装栈通过。
