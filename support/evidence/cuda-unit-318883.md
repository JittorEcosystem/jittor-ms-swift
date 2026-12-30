# InternLM-XComposer2.5-OL · CUDA L1/L2

`tests/test_align/test_template/test_audio.py::test_xcomposer2d5_ol`

MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · Transformers 4.56.2 · `Shanghai_AI_Laboratory/internlm-xcomposer2d5-ol-7b:audio`

每阶段实配一张 RTX 4090。两个后端均通过原始 pytest 节点，两个作业随后都以退出码 1 结束。311180.0 在 cscg-qh17 的原生阶段 JUnit 用时 28.421 秒，后续候选在 CUDA 初始化时失败。318846.0 在 cscg-qh04 的 Jittor 阶段 JUnit 用时 667.329 秒。回复一致，附加检查预期投影调用两次，实测三次。首次文本分数也有超阈值。

短序列注意力的首次累加改用融合乘加后，318883.0 在 cscg-qh04 使用原始 `_infer_model` 函数复核两套模板。数值验证沿用相同的本地权重、音频、种子和 CUDA 设置，未重跑 pytest。Swift 和 Jinja 模板的音频请求分别调用投影一次和两次。

每套模板的 128 行文本分数逐值一致，7 行音频分数最大绝对差为 4.0。每行 156,032 个分数。以双精度按 `0.01 + 0.01 × abs(PyTorch)` 逐元素核验，四次请求均无超差。贪心选择和回复全部一致，Jittor 后端回退为零。结论仅覆盖上述推理路径，不计训练或性能通过。

318883.0 用时 2,167 秒，正常退出。各后端的两种模板分别预热两轮、同步测量五轮。两次请求合计耗时的中位数，Swift 模板原生为 2.943 秒、Jittor 为 129.520 秒，Jinja 模板原生为 2.950 秒、Jittor 为 9.548 秒。两种模板的分配显存峰值相同，原生为 4,474,658,304 字节、Jittor 为 4,637,259,264 字节。执行顺序和缓存状态可能影响耗时，未授予性能通过。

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
