# ChatGLM4 repaired configuration

## Pinned template test

[Native and candidate receipts](chatglm4-native-324054.json) · 324054.0 (cscg-qh10) / 317820.0 (cscg-qh04). Each used one RTX 4090. Both passed the original Swift and Jinja second-response equality assertion with zero candidate fallbacks. Native used the model-created tuple KV cache. The candidate retained its documented BF16 profile. Both greeted the user and requested an image description since no file was attached. The default and Jinja second replies matched within each backend. Wording and scores differed across backends on turn two. The test checks text equality and has no training, recovery or performance requirement. Only template functionality is credited. Numerical and performance counts are unchanged.

## Earlier records

`tests/test_align/test_template/test_llm.py::test_chatglm4` · `ZhipuAI/glm-4-9b-chat` · [530dfd4b](https://github.com/JittorEcosystem/jittor-ms-swift/commit/530dfd4bd20cfd4376d7a23a621559d3f3277fc2)

Step 274489.0 had identical second-turn inputs but diverged at generated token 32. This configuration retained the legacy generation and rotary cache fixes from [3ebc4b0](https://github.com/JittorEcosystem/jittor-ms-swift/commit/3ebc4b07462bc56b5f4c29c5810dfc9b22ed9cf8) and used an FP32 output projection. The two templates agreed on the top token in all 55 corresponding calls. Calls 48 and 103 ranked 100000 ahead of 106016 by about 0.020 and 0.060 respectively. The original second-turn reply equality assertion passed.

Candidate step 275416.0 used one RTX 4090 on cscg-qh04 with a sampled peak of 20910 MiB. The run verified 24 files, passed one JUnit case and recorded zero fallbacks. Native step 254001.0 is historical context only. This separate configuration leaves pinned, numerical and performance counts unchanged. See the [device and file receipts](e-astra2-chatglm4-profile-20261218.json).
