# Validation: D group SGLang engine and interactive inference

| Official node | Hardware | Original assertion | Observed output | Scope |
| --- | --- | --- | --- | --- |
| `tests/infer/test_sglang.py::test_engine` | One RTX 4090 | 1/1 JUnit pass | Two nonempty replies among ten printed objects from two 20-request batches | Bounded L1 original pass |
| `tests/infer/test_sglang.py::test_infer` | One RTX 4090 | 1/1 JUnit pass | A nonempty reply to `Hello` before `exit` | Functional L1 original pass |

The test source and frozen model were retained. Job and step completion, original console, JUnit, and model asset trace were checked in the private D evidence. Both runs used the independent PyTorch/SGLang baseline; this summary does not claim a Jittor CUDA pass, L2 or L4 acceptance, or complete nonempty output for all engine requests. The stream original and the reward model score comparison remain separate open items.
