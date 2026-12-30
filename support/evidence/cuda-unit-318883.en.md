# InternLM-XComposer2.5-OL · CUDA L1/L2

`tests/test_align/test_template/test_audio.py::test_xcomposer2d5_ol`

MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · Transformers 4.56.2 · `Shanghai_AI_Laboratory/internlm-xcomposer2d5-ol-7b:audio`

Each phase used one RTX 4090. The original pytest node passed on each backend. Both jobs later exited with code 1. The native phase of 311180.0 on cscg-qh17 took 28.421 seconds in JUnit. Its subsequent candidate failed during CUDA initialization. The Jittor phase of 318846.0 on cscg-qh04 took 667.329 seconds in JUnit. All replies matched, but an extra runner check expected two projector calls and observed three. The initial text scores also exceeded tolerance.

Step 318883.0 on cscg-qh04 rechecked both templates with the original `_infer_model` helper after changing the first accumulation in short attention to fused multiply-add. This was a separate numerical verification using the same local weights, audio, seed and CUDA settings. It did not rerun pytest. Swift and Jinja made one and two projector calls respectively on their audio turns.

For each template, all 128 text rows matched exactly. Seven audio rows had a maximum absolute difference of 4.0. Each row had 156,032 scores. Across all four requests, no element exceeded `0.01 + 0.01 × abs(PyTorch)` in double precision. All greedy selections and responses matched. Jittor recorded zero backend fallbacks. This result covers only these inference paths. It carries no training or performance claim.

Step 318883.0 completed in 2,167 seconds. For each backend and template, two warm-ups preceded five synchronized measurements of the two-turn request. Median PyTorch and Jittor times were 2.943 and 129.520 seconds for Swift, and 2.950 and 9.548 seconds for Jinja. Peak allocated memory was 4,474,658,304 and 4,637,259,264 bytes respectively for both templates. These observations include the effects of execution order and cache state. They do not establish a performance pass.

## SHA-256

- test_audio.py · `ce21829b526f1f4b59831ca7918d3af6f62fbb236585e85a0e39548c8e5e2cb9`
- weather.wav · `cb86b70e0c77767a97c7a6faebf520cd0ac73b948540a497560d5b2fbef3744c`
- files.sha · `d9c1d8b44ccbc7c749d1825a9045adaeb1aadfb4583ae9ac0896cb303411affb`
- 318883.0 / case.py · `bf6d7a233c8407333cebb6d6a06c15c4b033c3c0ef519e87b19f22297b13a5df`
- 318883.0 / numerics.json · `e922497505a95538015e270680498a49216a2900789a9af7ffd4d77a75406638`
- 311180.0 / junit · `12f181469ed387ac665c80eeaa4d01235852681ccf22fd6bc86ced3e6ff3bc88`
- 311180.0 / report · `cb3ec7fb6c65158902a51e5a8ddb06361b82e98297ad3fab6ce10c5da2ee0415`
- 311180.0 / log · `0f6c982a8c53a36a3745100f4f87314279dd6f5cad4625aa07579304fb6176c1`
- 318846.0 / junit · `76b0ccb983149e9136d7608fbe05078adbae6ad2db710fce5b7398079d901fcc`
- 318846.0 / report · `b0a9f6e4d845620fdb50082f7d9e3ef2677de8def3cbf9790465b3a5df6f4cec`
- 318846.0 / log · `459e9739d2b67ce94ea3e2086050de799d1beb13efd2d01de7f5584575306838`
- 311180.0 / logits0 · `3b604f147d3eb19db44abb2b3b650763eb20ef4e7d8dfa9d55c9ffa8c4bf4e69`
- 318883.0 / logits0 · `3b604f147d3eb19db44abb2b3b650763eb20ef4e7d8dfa9d55c9ffa8c4bf4e69`
- 311180.0 / logits1 · `7ac4ddb594265046a0158e1527bea5d97b8833e833778397360776ef49526102`
- 318883.0 / logits1 · `655b71dce6eb5e22df973845148409f4a1172d6949ea5af85dacfebb0cceeb75`
- 311180.0 / logits2 · `3b604f147d3eb19db44abb2b3b650763eb20ef4e7d8dfa9d55c9ffa8c4bf4e69`
- 318883.0 / logits2 · `3b604f147d3eb19db44abb2b3b650763eb20ef4e7d8dfa9d55c9ffa8c4bf4e69`
- 311180.0 / logits3 · `7ac4ddb594265046a0158e1527bea5d97b8833e833778397360776ef49526102`
- 318883.0 / logits3 · `655b71dce6eb5e22df973845148409f4a1172d6949ea5af85dacfebb0cceeb75`
- 318883.0 / native / timings.json · `000d78ebf2ec74775f8f1d871cccc47647a7f5e5ac430d8d1943177b1251e64e`
- 318883.0 / candidate / timings.json · `5106ef586ee887f34e5bcf884e1f35bad9edf959d603344324b99e31287dcd14`
