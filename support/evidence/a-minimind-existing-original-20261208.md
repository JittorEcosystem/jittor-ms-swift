# A 组 MiniMind2 既有原例 / Retained A-group MiniMind2 original

固定上游 / Fixed upstream: [MS-Swift ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。精确节点 / Exact node: `tests/test_align/test_template/test_llm.py::test_minimind`。

## 中文

本记录复用既有作业，未重新运行原例。原生 PyTorch Step `242260.0` 与 Jittor Step `243323.0` 均为 `COMPLETED 0:0`，各自原始 JUnit 为 1 通过、0 失败、0 错误、0 跳过。两侧在 qh04 同一张 RTX 4090 上运行（物理卡0，逻辑卡0）；146个参数张量及1个buffer均在`cuda:0`。候选初始化与四次推理的fallback均为0。

模型为`gongjy/MiniMind2`，ModelScope revision `7f766192e51e906828bf982f54d5cf0537f6c69e`；七个必需文件均校验，权重SHA256为`71d2a54d625bb1a91bcde6a146f1bc32afe62ea1f7d067a8ffe4ee7dc810dee4`。官方测试体和断言保留，测试文件SHA256为`4c12e194ea80fff13ba45d69593945917b0b4521526e082832488ba0fe036327`。

环境边界：私有pytest插件解析冻结资产，从固定Llama注册中已有的MiniMind模型组补回旧`minimind`别名，并为仅在`__main__`下导入的引擎、请求配置、随机种子及logger补齐绑定。Jittor来源为个人提交`1adf60aee02b15e8f707d183da718eb565bc7abd`。这只证明该私有配置下的限定L1，不证明当前默认安装或未修复注册表可直接通过；私有修复交付仍单列。

冻结原始首提示的logits L2仍失败：6400个元素中121个超出冻结容差。Step`246705.0`的layer9诊断执行成功，但首个超限发生在各自未超限的attention/MLP输出经FP16残差累积之后，没有证明唯一可修复源操作，不计L2通过。原例仅推理，训练/恢复不适用；不授予性能通过，不以作业耗时作性能结论，聚合计数保持不变。完整A组适用GPU清单仍未完成。

## English

This record reuses retained jobs without replaying the originals. Native PyTorch Step `242260.0` and Jittor Step `243323.0` both ended as `COMPLETED 0:0`. Each raw JUnit contains one pass and zero failures, errors or skips. Both used the same RTX 4090 on qh04, physical index0 and logical device0. All146 parameter tensors and one buffer were on `cuda:0`; candidate fallback remained zero during initialization and all four inference calls.

The exact asset is `gongjy/MiniMind2`, ModelScope revision `7f766192e51e906828bf982f54d5cf0537f6c69e`. Seven required files were verified. The weight SHA256 is `71d2a54d625bb1a91bcde6a146f1bc32afe62ea1f7d067a8ffe4ee7dc810dee4`; the unchanged official test file SHA256 is `4c12e194ea80fff13ba45d69593945917b0b4521526e082832488ba0fe036327`.

Private pytest plugins resolved the frozen asset, restored the former `minimind` alias from the existing MiniMind model group in the fixed Llama registry, and supplied engine, request-config, seed and logger bindings otherwise imported only under `__main__`. Jittor came from personal commit `1adf60aee02b15e8f707d183da718eb565bc7abd`. This establishes bounded L1 for that private configuration, not support for the current default installation or unrepaired registry. Delivery of the private repair remains separate.

Frozen-logit L2 for the original first prompt remains failed:121 of6400 elements exceed the frozen tolerance. The successful layer9 diagnostic Step`246705.0` found the first threshold breach after FP16 residual accumulation of individually subthreshold attention/MLP outputs. It did not establish a unique source operation to repair and is not an L2 pass. The original is inference-only; training/resume are inapplicable. No performance pass is granted, job runtime is not a performance verdict, and aggregate counts are unchanged. The full applicable A-group GPU inventory remains incomplete.

## 原件索引 / Raw evidence index

Raw files remain outside this repository under the A worker evidence directory. Receipt: `evidence/desktop-minimind-existing-pass-revalidation-20261208.json`.

| Artifact | SHA256 |
|---|---|
| `native-242260/junit.xml` | `562551765b4ef88707acbb3619367b8f9804d620a3b68e3357c8e7e909e6a70a` |
| `native-242260/exact-assets-device-output.jsonl` | `cebed1f81e976850374a38476e6061e7ebf5afe9238ae8e85155c09ef9c7e1e0` |
| `native-242260/allocation.txt` | `296a476512051c2223c72d8fe3c1af8076df541600287da52f63b0415e001478` |
| `candidate-243323/junit.xml` | `4cd59666f7553cff7c055fc82fa529e2f8956a35e06b18e871ec1bfcd0389b2b` |
| `candidate-243323/exact-assets-device-output.jsonl` | `13b148926a70b30f34511b562b442b14c8cf40918b9bcce3460362faedaabded` |
| `candidate-243323/allocation.txt` | `961b123a61afde2021622843abcee45f03b2ee952d872e3fa5b4984efce7ff12` |
| `candidate-243323/source-identity.json` | `b1624812a9584a76737ef8ffb635f74d30f320b247bbecf9089a5a24872feba1` |
| `layer9-246705-terminal-audit-20261208.json` | `0d67201946d2e8e523d85735e8734fcbf3a142db380fc064f071182a70d1106e` |
