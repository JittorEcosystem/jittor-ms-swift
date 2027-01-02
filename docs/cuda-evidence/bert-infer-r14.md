# BERT inference CUDA evidence — r14 / BERT 推理 CUDA 证据 — r14

**Result / 结果:** L1 pass, L2 pass, L3 not applicable, L4 pass for the fixed configuration below. This is a bounded inference result, not a claim of general model or device support. / 以下固定配置的 L1、L2、L4 通过；L3 不适用。此结论仅限该推理配置。

| Layer / 层级 | Verified result / 已核验结果 |
| --- | --- |
| L1 | Job `192338`, step `192338.0`: completed, exit 0, one RTX 4090, Jittor CUDA enabled. Focused CUDA pytest passed. The unchanged official 1000-row workflow and both public sample strings passed. All four cumulative fallback ledgers were empty from process start to exit. / 作业完成、退出码 0；专项目标测试、原样 1000 行流程及两条公开样例通过；四份进程全程累计回退记录均为空。 |
| L2 | Independent Torch 2.11.0 CUDA logits on the same two strings: tokens, masks and labels equal; maximum absolute logits difference `0.01416786015033722`, within frozen `atol=0.08, rtol=0.02`. Loss and gradients do not apply to inference. / 独立 Torch CUDA 对照的输入及标签一致，logits 差值满足预设容差；损失和梯度不适用。 |
| L3 | Not applicable: stateless inference; no optimizer, scheduler or training checkpoint state. / 无状态推理，没有优化器、调度器或训练检查点状态。 |
| L4 | Passed the actual, unchanged upstream [`examples/infer/demo_bert.py`](https://github.com/modelscope/ms-swift/blob/88d727951203256baa564c643c651b6f8d90fd7e/examples/infer/demo_bert.py) workflow with `DAMO_NLP/jd:cls#1000`, seed `42`, and both public strings. This verifies the stated source/runtime pair only. / 原样上游脚本、固定数据集与种子、两条公开文本通过；仅适用于下述源码与运行时组合。 |

## Fixed identity and boundary / 固定身份与边界

- Upstream script source: `88d727951203256baa564c643c651b6f8d90fd7e` (88d). Actual installed ms-swift runtime: `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` (ff512), version `4.5.2`. The unchanged official 88d source ran against ff512; this was **not** a same-revision upstream installation. / 原样 88d 源码运行于已安装的 ff512 运行时，并非同修订版安装。
- Adapter revision: `5f54951420809667cff125a54bcf14d32f5d0208`; base tokenizer revision: `0ce35787ed267415fafc560d862acb51bd600fb7`; dataset revision: `641b647cf92650c8b94fed3ebb8f631e1ac2155f`; assets manifest SHA-256: `e98713befa67db4c59df56feb65201d5ce0efbd2b955ce1eeaf84fe123d85660`.
- Original verified receipt SHA-256: `928ab61b9cbf34a5fe5a49d0606b454a82306bffa7dfdddcc945d66dacbe12c8`; raw Slurm log SHA-256: `501adb7da26438035d530bf6dd039f9f613c6b5753fc53c3fbb0e39840ecf2f1`; artifact manifest SHA-256: `8ea00273aa31b305c2ec0191e90e6f21f8c3c338d15573db26f40157fc165908`; contract SHA-256: `e817305640e5657267068931b4ad2a2267be0362972420f39d34726997f93347`; submission request SHA-256: `d3ce14aac4e412e3bc8b9c929f18948ed785ba5e51b919ffd567132224045e28`.

## Prior failure and delivery / 先前失败与交付

- r13, step `192322.0`, **failed** with exit 1: `ModuleNotFoundError: triton.compiler` at compat triton backend `real_triton()`. The r14 dependency overlay added official PyPI `triton==3.6.0`, required by the independent Torch 2.11.0 oracle; wheel SHA-256: `e8e323d608e3a9bfcc2d9efcc90ceefb764a82b99dea12a86d643c72539ad5d3`. Audit, tests and fallback behavior were unchanged. / r13 失败记录保留；r14 仅补足任务依赖，未更改审计、测试或回退行为。
- Source delivery is on the personal branch `fix/bert-infer-88d-bootstrap-path-20261119`, commit `43360212c571465e64ef0b887e877da82c7b1cfa`, tree `84b8f902e5d6321c20d473741813815efe2397d1`. This page is the separate evidence publication on this repository's main. / 个人分支承载源码交付；本页是独立的 main 证据发布。

## Source equivalence / 脚本复核

[Original script](https://github.com/modelscope/ms-swift/blob/88d727951203256baa564c643c651b6f8d90fd7e/examples/infer/demo_bert.py) · [Pinned script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py)

The two scripts match byte for byte. The r14 process already used the pinned Swift runtime. Count one verified CUDA configuration using the original run, with no new performance claim. The separate BERT GPTQ unit test merges and quantizes the adapter. It does not execute this classification example.

两个提交的脚本逐字节一致。原运行已使用固定版本的 Swift，复用 r14 计入一个 CUDA 分类推理配置。数值对照仅覆盖两条公开输入，不代表全部评论逐条对齐，不新增性能结论。BERT GPTQ 单测仅涉及适配器合并及量化，不替代本例的推理记录。

| Revisions / 两版一致 | Value / 数值 |
|---|---|
| Bytes | 2185 |
| Git blob | `3969c15348cb363f47c0d1a19414d570cbc9d5b2` |
| SHA256 | `bc2944b05d80d3bcf80ab151b05139d4941f2bffacce6c4e7d93f98ee9e8e4b3` |

```bash
# Run in an upstream ms-swift clone containing both revisions.
set -eu
for rev in 88d727951203256baa564c643c651b6f8d90fd7e ff5128777dd3dc5538f1a95fbcc29442c327d7d2
do
  test "$(git rev-parse "$rev:examples/infer/demo_bert.py")" = 3969c15348cb363f47c0d1a19414d570cbc9d5b2
  git show "$rev:examples/infer/demo_bert.py" | shasum -a 256
done
```
