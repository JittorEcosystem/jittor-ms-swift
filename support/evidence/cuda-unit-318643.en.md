# Qwen-Audio-Chat · CUDA L1/L2

`tests/test_align/test_template/test_audio.py::test_qwen_audio` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · Transformers 4.46.3

Both backends passed the unchanged official test once on one RTX 4090 per step. The runner preserved Slurm device isolation, resolved the nine model shards and weather.wav locally, and recorded the last-position logits on CUDA. Both assistant replies and all greedy token IDs matched. Jittor recorded zero backend fallbacks.

| Run | Step | Node | JUnit seconds |
|---|---|---|---:|
| PyTorch | 313697.0 | cscg-qh04 | 104.365 |
| Jittor | 318540.0 | cscg-qh06 | 666.549 |

The first Jittor run matched the nine text rows exactly. Its audio logits differed by up to 0.25. With absolute and relative tolerances of 0.01 and the original PyTorch values as reference, 567,285 entries were outside tolerance in double-precision comparison.

The audio fix uses an ordered projection, explicit causal attention and ordered normalization. Step 318643.0 ran the original `_infer_model` audio turn on cscg-qh04 with one RTX 4090 in 921 seconds. It reused the verified first reply, matched the input to the language model, and checked 32 layers at each cache length from 101 to 112. All 13 rows matched exactly with zero fallbacks. This is a split numerical comparison. The corrected turn did not run the full pytest node again. The result covers this inference configuration only.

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
