# Qwen-Audio-Chat · CUDA L1/L2

`tests/test_align/test_template/test_audio.py::test_qwen_audio` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · Transformers 4.46.3

两端各通过一次未修改的官方用例，每个 Step 实配一张 RTX 4090。运行器保持 Slurm 设备隔离，在本地解析九个权重分片和 weather.wav，记录每次生成时 CUDA 上末位置的分数。两次回复和全部贪心词元一致。Jittor 后端回退为零。

| 框架 | Step | 节点 | JUnit 秒数 |
|---|---|---|---:|
| PyTorch | 313697.0 | cscg-qh04 | 104.365 |
| Jittor | 318540.0 | cscg-qh06 | 666.549 |

首次 Jittor 运行的文本 9 行分数逐值一致。音频分数最大绝对差为 0.25。以原生值为基准，绝对和相对容差均取 0.01，双精度比较有 567,285 项超差。

音频修复采用固定投影计算顺序、显式因果注意力和有序归一化。318643.0 在 cscg-qh04 使用一张 RTX 4090，用时 921 秒，复用已核实的首轮回复，执行原始 `_infer_model` 的音频轮。语言模型输入相同，缓存长度 101 至 112 各核 32 层，音频 13 行分数逐值一致，后端回退为零。数值对照分段完成，修复后没有重跑整条 pytest 节点。结论仅覆盖这套推理配置。

## SHA-256

- test_audio.py · `ce21829b526f1f4b59831ca7918d3af6f62fbb236585e85a0e39548c8e5e2cb9`
- weather.wav · `cb86b70e0c77767a97c7a6faebf520cd0ac73b948540a497560d5b2fbef3744c`
- 313697.0 / 318540.0 · logits 9 × 155947 · `9eda4a2d7d544cf7eeba873426e499e978c4b8178b5dd8dac6968c7c035d9d54`
- 313697.0 / 318540.0 · UTF-8 · `fc29a7437f22c50dd727e9d1a2ba1321a45fae6128d31c1a9b45a7c7350b1ea4`
- 313697.0 / 318643.0 · logits 13 × 155947 · `2eb467952c40169a98c5e15bcb494c8baa5810b758fff2c76948b5b2b1e9516a`
- 313697.0 / 318643.0 · UTF-8 · `766a36c9c18dedd0f989f06dd54a512f8ef1fd49e4ade7b5b2f753ac9895a7f2`
- 313697.0 · report.json · `0e015b83c0e5bed880e2706e3addc4aec822d716b1a73952bf058699bf4b62b8`
- 313697.0 · junit.xml · `fae19fa88d23b92d4ecd6c15344f44dff57170c3d3900e32349e1d9d30cbca13`
- 318540.0 · report.json · `df8ce40f342e3228ddce73c418b9c01d1fd89bd2e6d755f13be76124d6607870`
- 318540.0 · junit.xml · `2739ec13aaefcf4af728b217ed2173abdf68859338daace5afe596b681efd2a9`
- 318643.0 · report.json · `dadc3851ecf39c028da300fe363c9457ef8b650f16071608c7c617f4ca68da5c`
- 318643.0 · audio_input.npy · `c837f4c2d9a45f093f52bf5d837e3bf4da6f1bb1a8899a008afc26353bbe2495`
- 318643.0 · manifest · `fbae4e6d478aa6c71256788614940c85a1a6a9f163b91c0a26e85d13a4b9c628`
- 318643.0 · candidate.log · `8469b72df4285bc54274758cc9036009f3e867da695ac290e7603601053ae7f3`
