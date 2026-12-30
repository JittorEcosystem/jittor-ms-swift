# InternLM2 reward training and merged inference

`tests/train/test_ppo.py::test_rm` · MS-Swift `ff512877` · One RTX 4090 per step

[Original pytest and shared checkpoint inference](a-ppo-rm-20261218.en.md) records L1 for native 248799.0 and candidate 276974.0. The earlier candidate discrepancies remain documented. L2 and L3 use segmented measurements with the repaired configuration. These segments do not count as new pytest runs. The example makes no training resume or performance assertion. L4 was not measured.

## Numerical and training state checks

Shanghai_AI_Laboratory/internlm2-1_8b-reward used hjh0119/shareAI-Llama3-DPO-zh-en-emoji#100 with a 0.01 validation split, batch size 2, accumulation 4 and one epoch. The last window contained two microbatches. The model and dataset manifest checks, FP16 dynamic scaling and upstream assertions were preserved. The candidate used ordered attention softmax reductions including two sequences in the final batch. Width 695 was observed 24 times.

- 316446.0 and 317999.0 cover 241 initial trainable tensors and the first 16 microbatches. Microbatches 6–8 use repaired captures from 318804.0 and 318818.0. Both sides skipped three overflowing attempts with unchanged parameters. The scale fell from 65536 to 32768, 16384 and 8192. The first applied update matched exactly for parameters and both AdamW moments.
- 318897.0 and 318969.0 cover microbatches 17–20. Native 319012.0 and 319028.0 cover 21–50. The candidate reused verified records 21–49 from 319113.0. After restoring matching update 12 state and accumulated gradient 49, 319199.0 measured only microbatch 50 and update 13. 319078.0 and 319171.0 supplied restoration boundaries.
- Inputs and 241 accumulated gradient fingerprints per microbatch matched across all 50 microbatches, including overflow locations. The only nonzero candidate minus native losses were +1.49e-8, +1.49e-8, −1.49e-8 and +2.98e-8 at 4, 5, 9 and 14. Ten updates were applied. At steps 5, 10 and 13 all 241 adapter tensors and both AdamW moments matched 261169.0 exactly under the existing absolute and relative tolerances of 1e-5 and 1e-4. Candidate backend fallback counts were zero.
- Adapter files from 248799.0 and 261169.0 had matching hashes at all three checkpoints. Step 13 SHA-256 was `9e8abe0637000db6ff40ef76f702badc3ab045f698f47bd75e31516bad71924a`. Merged inference with the same weights scored 3.65625 on 261095.0, 261129.0 and 285213.0.

Only independently checked arrays were used from failed jobs. 318460.0 supplied restoration inputs. 318804.0 failed a forward call count check after saving microbatch 6. 318897.0 recorded gradients before the native optimizer device check failed. 319199.0 superseded microbatch 50 from 319113.0. Original step states and report digests follow.

| Step | Node | GPU | State | Elapsed | Report SHA-256 |
|---|---|---|---|---|---|
| 316446.0 | cscg-qh04 | 7 | COMPLETED | 00:00:49 | `55bbc371e8ac0b40e7b233f6a905a57e760479e68318d5a4992639028ed16193` |
| 317999.0 | cscg-qh04 | 4 | COMPLETED | 00:18:40 | `913b3ffcb2e395268ad4051bb1601fb017924572e9cfb53593c54aac42b6e441` |
| 318460.0 | cscg-qh04 | 1 | FAILED | 00:15:59 | `d657b0b6e004b2a379d2207d6a9777d9b97d3202c795d12682557843538a76c9` |
| 318804.0 | cscg-qh04 | 7 | FAILED | 00:15:14 | `953f6946beb5940755e300045cb726a22ca28a34e3e2d5d7f6cf1840a5d687c7` |
| 318818.0 | cscg-qh04 | 4 | COMPLETED | 00:14:08 | `a28dea01aa8b3c4c44d9a4bc8f51dfbc2f456c9cc0f6794c29151d2a7fe66054` |
| 318897.0 | cscg-qh04 | 5 | FAILED | 00:00:39 | `e6304fe5b6aa7145f6bce5964f7235e42f837c0013f3fe3f5901f9942a6e78e7` |
| 318969.0 | cscg-qh13 | 2 | COMPLETED | 00:16:39 | `4d2747e77049eb72501098b36777e6cd1c1f81d57752b15cced68f0612bbf5f8` |
| 319012.0 | cscg-qh04 | 7 | COMPLETED | 00:00:27 | `7a9eec7a725146e9f185851c955805ee680559a17e4fc4d287ac230f404a480c` |
| 319028.0 | cscg-qh04 | 4 | COMPLETED | 00:00:21 | `2eacee1d4dad86660c8ccd61026cc631dbb594c4437f762715dfaf5f2c712489` |
| 319078.0 | cscg-qh10 | 7 | COMPLETED | 00:00:25 | `7480def6b4c4569d1ce7ecd984e349d4dc71a33cd3e5c00c684195b774d11f24` |
| 319113.0 | cscg-qh04 | 0 | FAILED | 00:19:21 | `59cdf20cd228316d7815f84a888fe04a8a7becdf426f4dabcb1f75887d8a3c36` |
| 319171.0 | cscg-qh06 | 4 | COMPLETED | 00:00:21 | `6669db354d670223970b01ad653f4747207109a4e3095ee9a5d2215917873ca6` |
| 319199.0 | cscg-qh04 | 3 | COMPLETED | 00:17:41 | `9199c8f1215cfb3f5e5c3f09d25d7db6cc42446c9356cd9df225fd4e799564ef` |
