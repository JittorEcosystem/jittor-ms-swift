# MiMo-7B-RL-0530 repaired configuration

`tests/test_align/test_template/test_llm.py::test_mimo` · `XiaomiMiMo/MiMo-7B-RL-0530` · [b610b757](https://github.com/JittorEcosystem/jittor-ms-swift/commit/b610b757760e356ec629ec9ff9fe7c15bfdaedec)

In step 274083.0 the first-turn inputs matched and the generated sequences diverged at token 105. This configuration keeps the BF16 backbone and projects the output in FP32 using FP32 inputs and weights. Of 512 projections, calls 105 and 361 both ranked 102130 ahead of 87267 by about 0.054 and 0.059 respectively. Scores still differed. The default and Jinja templates passed the original exact second-turn reply assertion.

Candidate step 275377.0 used one RTX 4090 on cscg-qh04 with a sampled peak of 18076 MiB. The run verified 18 files, passed one JUnit case and recorded zero fallbacks. Native step 253602.0 is historical context only. This separate configuration leaves pinned, numerical and performance counts unchanged. See the [device and file receipts](e-astra2-mimo-profile-20261218.json).
