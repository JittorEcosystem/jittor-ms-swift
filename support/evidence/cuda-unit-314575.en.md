# Qwen2-VL-7B-Instruct · LoRA · CUDA L1

[`tests/train/test_freeze.py::test_lora_aligner`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

Jittor 2.0.2 · Transformers 5.13.0 · Qwen/Qwen2-VL-7B-Instruct `ddf2be4`

Single-GPU functional control. The native PyTorch reference is 299815.0. Jittor step 314575.0 used one RTX 4090 on cscg-qh04. Both job and step exited successfully. The test requested devices 0,1. The allocation guard kept device 0 visible. Two-GPU execution, numerical parity and performance remain unverified.

The upstream test and assertions were unchanged. The run used local copies of the original model, COCO and Alpaca inputs and individually checked images. The Jittor entry point used tensorboardX for training logs and exposed existing gradient clipping functions under the public names required by Accelerate. All parameters were on cuda:0 during training. Both backbones were frozen. Only the 151,552 aligner parameters were trainable. The run used 38 training and two validation examples, completed five updates and saved a checkpoint. Backend fallback counts were zero before and after. JUnit recorded one pass in 680.445 seconds with no errors, failures or skips.

[Archived training logs](align-first-sample.json) show the same 156 input IDs and labels for the printed example under Transformers 5.13.0. The logs do not establish identical batches. First-step loss was 2.416 on PyTorch and 7.394 on Jittor. Token accuracy was 50.68% and 4.063%, respectively. The reported training losses were 1.297 and 7.619. Numerical parity remains unverified.

A [CPU probe of the two rotary modules](align-meta-317239.json) used the same Jittor source revision listed in the training log. In the meta context, the empty tensor used by Transformers reported CPU. Both modules were marked initialized during `post_init()`. Native PyTorch deferred initialization. The training log did not record these flags. This probe does not establish the cause of the five-step loss difference.

SHA-256

- raw.log `e6dd3f8fe0346e116a6c4233534230c3df4bb07ade78383f8342ad2155e6f897`
- receipt.json `745ce8a6ad73cfd930e9e89f3de72b683cb21ca83b7c334849dd0123867b8fa8`
- junit.xml `9417b7dd0887d68c2f533384339116027be40fc5a171d5c4385b24867c5a3e30`
- device `d36dc366c554d1dd9fb904f0638ffad4a792d2c9581bfa1b7dbae1b8b068a0e2`
- sacct `3cc21fe10717402fc02d494048f69d22d2ab32b489f2c05eb98d7fa5b6eaa3c6`
- step `c8dc451d8445a19d2431ae789024f938d263264a130b343c18a24656a344c30f`
- test_freeze.py `5b765906cd054fdfdb43b3963148a95c90896ad90cc8186bbccdc8d389fc4b36`
- launcher manifest `4e07a01b8faa7c99e5cbf967009ad62b0f25a10e412c99e5d5f236fac6f2b77f`
- trainer_state.json `b2a973418236363f78750a3a7dd53a06237865393e62c6728f8ed25880b21d70`
- args.json `b912cf2d80e2c7f4bfe3652d574a58526a2d8c30f422bda13588b600b086cb1f`
- adapter_config.json `ab70234a4410fc1b20151a84da1ab04ea490ad678f70d8094261d21984ea9f28`
- adapter_model.safetensors `31a6f65bfaabdd86c2a3eb12c54597f92596d00fdaeff9331578b1e127e99536`
