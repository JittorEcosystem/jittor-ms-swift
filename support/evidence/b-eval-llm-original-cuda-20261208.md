# B 组 OpenCompass ARC-c 原例 / B-group OpenCompass ARC-c original

固定上游 / Fixed upstream: [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，仅 [`tests/eval/test_eval.py::test_eval_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/eval/test_eval.py)。

## 中文

独立原生 PyTorch 与 Jittor 修复分支分别在一张实际 RTX 4090 上完成官方原例，JUnit 各为 1 通过、0 失败、0 错误、0 跳过。保留原 Qwen2.5-0.5B-Instruct、transformers 推理后端、OpenCompass、ARC-c 和 `eval_limit=10`。两侧均留存 10 条非空预测、10 次成功的 chat-completions API 响应及结果文件，准确率均为 80%（8/10）；结论只覆盖这 10 条样本，不外推完整数据集质量。

原模型权重 SHA-256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`，冻结数据 SHA-256 为 `55224364abd2477f66a9a57c5cbef109fb71d83019aa5e37aec0e7ab757746ca`，两侧验签一致。Jittor 使用独立源码提交 `f1d71146e8c3475dfbb67c9e6a700f2c6a37e2e9`，补齐依赖导入所需的 checkpoint 设备 RNG 接口；模型服务子进程记录了实际 Jittor 模块、1 张 RTX 4090 及已加载 core SHA-256 `976e81ccef95eea85179b99088dad0eb29c96445c3791cf90e6c76f6f3ab64aa`。本结果限定于记录的修复分支和包装器，不证明其他已安装版本通过。

此原例的 L1 流程通过，原任务输出与指标均已核验。没有额外逐张量/logits 数值断言，不据相同准确率声称张量 L2 对齐。原函数不训练、不保存恢复，也不设置性能 benchmark 或阈值，L3/L4 依据源码不适用，不记为通过。补齐导入接口不构成训练 RNG/恢复验收。原始 JUnit、预测、源码与实际子进程回执仓外留存；旧失败保留。父进程 allocator 记录不代表模型服务峰值；不作速度或显存优势声明。

## English

Independent native PyTorch and the Jittor repair branch each completed the official original on one actual RTX 4090: one JUnit pass and zero failures, errors or skips. The original Qwen2.5-0.5B-Instruct model, transformers inference backend, OpenCompass, ARC-c and `eval_limit=10` were retained. Each run saved ten nonempty predictions, ten successful chat-completions API responses and the result file. Both reported 80% accuracy (8/10). This result covers only those ten samples and does not establish full-dataset quality.

The model weight SHA-256 was `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`; the frozen data SHA-256 was `55224364abd2477f66a9a57c5cbef109fb71d83019aa5e37aec0e7ab757746ca`. Both runs verified these identities. Jittor used independent source commit `f1d71146e8c3475dfbb67c9e6a700f2c6a37e2e9`, which supplies the checkpoint device-RNG helpers required by a dependency import. The spawned model service recorded its actual Jittor module, one RTX 4090 and loaded-core SHA-256 `976e81ccef95eea85179b99088dad0eb29c96445c3791cf90e6c76f6f3ab64aa`. The result is limited to the recorded repair branch and wrappers; it does not validate other installed versions.

L1 original-test execution passes, with the original task outputs and metric checked. The original adds no paired tensor/logit assertion; equal accuracy does not establish tensor L2 alignment. It performs no training, save/resume or performance benchmark with a threshold, so L3/L4 are source-backed inapplicable, not passes. Supplying import helpers does not validate training RNG or checkpoint recovery. Raw JUnit, predictions, source and child-process receipts remain private; earlier failures are retained. Parent allocator readings do not represent the model service's peak memory. No speed or memory advantage is claimed.
