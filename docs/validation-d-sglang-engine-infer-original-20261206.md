# Validation: D group SGLang engine and interactive inference

| Official node | Hardware | Original assertion | Observed output | Scope |
| --- | --- | --- | --- | --- |
| `tests/infer/test_sglang.py::test_engine` | One RTX 4090 | 1/1 JUnit pass | Two nonempty replies among ten printed objects from two 20-request batches | Bounded L1 original pass |
| `tests/infer/test_sglang.py::test_infer` | One RTX 4090 | 1/1 JUnit pass | A nonempty reply to `Hello` before `exit` | Functional L1 original pass |
| `tests/infer/test_sglang.py::test_engine_stream` | One RTX 4090 | 1/1 JUnit pass; no nonempty-output assertion | First generated token was EOS; streamed text was empty | Functional L1 original pass under its original assertion; no nonempty-reply claim |

The test source and frozen model were retained. Job and step completion, original console, JUnit, and model asset trace were checked in the private D evidence. The engine test's ten printed objects align with frozen prompts containing gold assistant answers: eight stopped with empty text after one token, and two produced distinct 39-token continuations outside the frozen answer. This does not establish the cause of stopping or the quality of the other 30 responses. The official stream input included a gold final assistant answer; a separate check without that answer produced a nonempty stream, but it cannot substitute for the original input. These independent PyTorch/SGLang results do not claim a Jittor CUDA pass, L2 or L4 acceptance, or complete nonempty output for all engine requests. Reward model score alignment remains a separate open item.
