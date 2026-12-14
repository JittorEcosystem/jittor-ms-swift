# A: two original CPU dataset and tool-message cases

Pinned MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. This batch supplies the missing Candidate execution while reusing independently passed Native stages:

- `tests/llm/test_custom.py::TestCustom::test_custom_dataset`
- `tests/llm/test_template.py::TestTemplate::test_tool_message_join`

Candidate ran through the public Torch shim on Apple ARM64, Python 3.11.18 and NumPy 1.26.4. Both original nodes passed setup/call/teardown with zero skips; an actual CPU tensor probe passed and fallback remained zero. Native retained originals passed all three phases on independent x86_64 CPU. Nine downstream versions match. Swift is a genuine installed wheel: all 532 payload hashes match the pinned source before/after execution and across Native. Framework provenance is `c9f110a` plus the Mac type-binding patch identified in the receipt, without claiming an unmodified C9 or current default installation.

The exact public assets are unchanged: STS-B revision `8363f97a07485d7558ce484207a5504563de5b9b` and Qwen2.5 processor revision `16c174980d8a1492910551634b4969e69cdc2444`. Resolvers are the same verified versions used by Native, mapping asset paths and the original literal's registry types. No model weights, upstream-test changes, production mathematics changes or assertion changes are introduced.

L1 and original CPU behavior pass: 5749 rows and ordered `messages,dataset` columns, and complete decoded strings matching original ground truth for both `react_zh` and `qwen_zh`. Behavioral parity is limited to those assertions; equality of all unobserved preprocessed rows is not claimed. There is no differentiable numerical/gradient path, training/state trajectory, or original performance benchmark/threshold. No numerical L2, training L3, performance L4 or CUDA claim is invented. Retained failures are the initial missing `json_repair` import and the dataset's default unwritable cache; fixed small dependencies and a private writable cache enable the missing case without rerunning the already passed template case.

CPU is now **14/22 passed, 8 not fully accepted**: four official conditional skips, one internal early return and three other blocked cases remain separate. GPU remains **43 complete /65 remaining**, counted independently. [Per-node provenance, versions and raw-file hashes](a-cpu-data-template-original-20261214.json). This is not full-library, model-inference, training or performance certification.

The scoped source fix is published as `bb7bd8835f5e80e6007bcdbcadaec7c34c7a61cc` in [draft PR #10](https://github.com/King-Wood-Shen/jittor/pull/10). The two executed production file hashes match that commit; raw run receipts retain the original dirty baseline/patch SHA, without being rewritten as clean execution. Broader gate failures remain explicit; no mainline/default-installation claim is made.
