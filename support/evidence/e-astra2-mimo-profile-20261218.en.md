# MiMo-7B-RL-0530 repaired configuration

## Pinned template test

[Native and candidate receipts](mimo-native-324041.json) · 324041.0 (cscg-qh06) / 317410.0 (cscg-qh15). Each used one RTX 4090. Both passed the original Swift and Jinja second-response equality assertion with zero candidate fallbacks. Both backends used 26 and 168 prompt tokens for the two turns. Both recognized the greeting and image placeholder. Each generation reached the 128-token cap inside an unfinished reasoning segment. This verifies template consistency only. Final answer quality remains unknown. The original candidate exceeded score bounds on turn two. The later direct packed profile is separate. The test checks text equality and has no training, recovery or performance requirement. Only template functionality is credited. Numerical and performance counts are unchanged.

## Earlier records

`tests/test_align/test_template/test_llm.py::test_mimo` · `XiaomiMiMo/MiMo-7B-RL-0530` · [b610b757](https://github.com/JittorEcosystem/jittor-ms-swift/commit/b610b757760e356ec629ec9ff9fe7c15bfdaedec)

In step 274083.0 the first-turn inputs matched and the generated sequences diverged at token 105. This configuration keeps the BF16 backbone and projects the output in FP32 using FP32 inputs and weights. Of 512 projections, calls 105 and 361 both ranked 102130 ahead of 87267 by about 0.054 and 0.059 respectively. Scores still differed. The default and Jinja templates passed the original exact second-turn reply assertion.

Candidate step 275377.0 used one RTX 4090 on cscg-qh04 with a sampled peak of 18076 MiB. The run verified 18 files, passed one JUnit case and recorded zero fallbacks. Native step 253602.0 is historical context only. This separate configuration leaves pinned, numerical and performance counts unchanged. See the [device and file receipts](e-astra2-mimo-profile-20261218.json).
