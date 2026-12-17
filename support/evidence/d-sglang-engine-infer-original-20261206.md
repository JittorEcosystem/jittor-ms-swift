# D group SGLang original tests

At source revision `ff512877`, the unchanged official `tests/infer/test_sglang.py::test_engine` and `tests/infer/test_sglang.py::test_infer` each completed on one NVIDIA GeForce RTX 4090 with the frozen Qwen2.5 0.5B Instruct model. These were independent PyTorch/SGLang baseline runs. Both returned process success and one passing JUnit case; they do not establish a Jittor CUDA pass.

The engine test issued two batches of 20 requests. Its console printed ten responses, of which two contained nonempty generated text. The five printed prompt lengths in each batch match frozen inputs containing both the user message and its gold assistant answer. Each batch had four one-token empty stops and one 39-token continuation; the two nonempty texts were outside the frozen answer and differed from each other. This is a bounded input/output observation, not a measure of answer quality or the 30 unprinted responses. The result supports the original assertions and those observed replies; it does not establish that every response was nonempty.

The interactive infer test used the frozen `Hello` then `exit` input and printed a nonempty generated reply before exit. Its original functional L1 side passed.

The separate official `test_engine_stream` returned process success and one passing JUnit case on its unchanged frozen input. Its first generated token was EOS, so it emitted no nonempty text. The official body passes a supervised row containing the final assistant answer through the template and has no nonempty-output assertion. Under the December 7 acceptance rule, completion with the original assertion is a functional L1 pass for this official input. The empty streamed text remains an observed limitation; this result does not establish a nonempty reply.

A separate D-only check removed that gold assistant answer from the input and observed a nonempty streamed reply on one RTX 4090. That changed input is supplemental evidence, not a result for the official input. Reward model score alignment remains open. No model or official test body was changed for these results.
