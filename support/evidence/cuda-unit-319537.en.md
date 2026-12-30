# Qwen2.5 training and inference on JD review classification

The original test uses Qwen2.5-1.5B-Instruct, DAMO_NLP/jd:cls#2000, LoRA and two classes. It holds out 1% for validation and trains for one epoch with batch size 2 and four accumulation steps. Existing L1 and L3 evidence stands. This segmented L2 comparison covers the repaired configuration. It makes no default environment or performance claim.

## Final inference

Both runs used checkpoint-248 from 319050.0. The candidate enabled a task-specific BF16 causal attention kernel. In 319393.0, one of 20 inputs had 562 tokens and exceeded the 512-token dispatch limit. Its second score differed by 0.01953125 and the kernel call count assertion failed. We retained the 19 exact matches and kept both out-of-tolerance scores from 319422.0 after increasing only the input limit. On fixed QKV tensors, 319439.0 found the first difference at index 64. With 128-key tiles, 319443.0 matched the first 384 positions. Step 319454.0 used two segments with log-sum-exp normalization for the 562-token input. Two first-layer values differed, with maximum absolute error 0.000030517578125. Step 319537.0 checked only the third input using this configuration. All 20 sets of messages, labels, dataset fields, responses and logprobs and all 40 classification scores matched native 319074.0 exactly. Candidate backend fallback counts were zero. Each step used one RTX 4090.

| Step | Node | Elapsed | State | Candidate kernel calls | Report SHA-256 |
|---|---|---|---|---|---|
| 319074.0 | cscg-qh10 | 00:00:14 | COMPLETED | 0 | `eb8377494ba4b02d50c279672fd6af300102a14322e3d72e96cc15136b9e1574` |
| 319393.0 | cscg-qh04 | 00:13:52 | FAILED | 532 | `206667fec374be66248569b8baff7b9ed9fe5322044dc7bff829fa151289448a` |
| 319537.0 | cscg-qh09 | 00:11:40 | COMPLETED | 28 | `4f4117576168e006f999e7ad7ce4f5cdb417d1948f10ff98920c63c58f9f8554` |

checkpoint-248 SHA-256 `56156686b4e632d649acad67b132276d67eb52e916f274daf8352c5385c32827`

## Segmented classification training evidence

The official MS-Swift `ff512877` node is `tests/train/test_cls.py::test_llm`. The original native pytest run is documented in [239252.0](a-cls-llm-original-20261208.md). The candidate pytest run with the prefetch fix is documented in [251900.0](a-cls-llm-prefetch-fixed-20261209.md).

The 35 candidate reports below cover 990 microbatch gradient checks and the parameters and both optimizer moments at 248 updates. Counting each training position once gives 1,734 checks. Each step used one RTX 4090. For failed jobs, only verified results before the first mismatch contribute. The segments resumed from saved state, so their durations cannot establish continuous training performance.

| Candidate step | Node | Elapsed | State | Reference or restore source | Microbatch gradients | Parameters and both moments | Report SHA-256 |
|---|---|---|---|---|---|---|---|
| 291711.0 | cscg-qh04 | 00:19:47 | COMPLETED | 284002.0 | 1–4 | 1 | `7faefef392ca7d7247cd99ec3621883479ad99af355e23886783c43a08471a04` |
| 292445.0 | cscg-qh04 | 00:19:28 | COMPLETED | 292387.0 | 5–17 | 2–4 | `03d192924654079c0427fc6f88c5d5f87dd42be14a77f3348fac96a22639c2cc` |
| 294597.0 | cscg-qh06 | 00:18:27 | COMPLETED | 292387.0 | 18–20 | — | `611fb8c3322e0396319e2edbe39e86b9a1185c3f5fbcb6ba4fb2ef7ad55ca8b5` |
| 311234.0 | cscg-qh04 | 00:08:28 | COMPLETED | 311122.0 | — | 5 | `ec112a7f949cf5addd3c4d0e9f8abcaacdfc1de43f5041046f1bede72cc6b5e9` |
| 311461.0 | cscg-qh10 | 00:19:43 | FAILED | 292387.0 | 21–29 | 6–7 | `4f7472a18dc55c01b9f48c23d05efa75562029d6670d70fd7940a5d16f4be338` |
| 312981.0 | cscg-qh08 | 00:18:59 | COMPLETED | 292387.0 | 30 | — | `b89ee204d88620ce94b834d71e19ede76597a3e889081966cae0b7e68806ab5f` |
| 313100.0 | cscg-qh08 | 00:23:05 | FAILED | 292387.0 | 31–37 | 8–9 | `7caebb6cbd8dad7951cca5432ad49645acf0fa74036e89bd37b270ee8f3e82b8` |
| 313699.0 | cscg-qh04 | 00:20:55 | COMPLETED | 292387.0 | 38–40 | 10 | `ea9b47d47b9a6b64acb45bd60d20cb6b122a160972fff8075d06ce8f41cf63d6` |
| 315134.0 | cscg-qh04 | 00:21:08 | FAILED | 314889.0 | 41–50 | 11–12 | `4deabeb62d2d134b504849b365ecfb4321f82ede5e4d66109fca7dec571bf5d2` |
| 315477.0 | cscg-qh04 | 00:17:21 | COMPLETED | 314889.0 | 51 | — | `e62558704865805c65e2dca14331277876df96e7f581475e74389d9624b38156` |
| 315540.0 | cscg-qh04 | 00:19:22 | COMPLETED | 314889.0 | 52 | 13 | `2575e63ce9f16a399db264bf7191f30874aba2cfabc0569b7663b1adc691e03a` |
| 315719.0 | cscg-qh04 | 00:24:06 | COMPLETED | 314889.0 | 53–80 | 14–20 | `ee6c297f83179ab688320e4bac44f6548b1cae349404b34e7746c3fe41811c24` |
| 315987.0 | cscg-qh06 | 00:24:21 | COMPLETED | 314889.0 | 81–120 | 21–30 | `4674431efc8145864786557e9def0dac6b540ebb5ba3926ebca73ea4cbb708ff` |
| 316105.0 | cscg-qh04 | 00:23:55 | COMPLETED | 316024.0 | 121–160 | 31–40 | `faeb92251dfdf43bff9e15272f4594f911a03421d71175fccb58619ec34acda9` |
| 316246.0 | cscg-qh04 | 00:24:47 | COMPLETED | 316024.0 | 161–200 | 41–50 | `dc773f1efa6096a511a9a729a37c21bf1cc60cb02c4578ca5ada9b8d42a20933` |
| 316410.0 | cscg-qh04 | 00:24:52 | COMPLETED | 316110.0 | 201–240 | 51–60 | `5607edf1fc19041b30c303aa010fc0a7c81a4d38f3c0644fcd2ff50e953700bd` |
| 316642.0 | cscg-qh04 | 00:24:52 | FAILED | 316110.0 | 241–274 | 61–68 | `e8d6587496b478495da01494b7778133e1862bd2b6b8ec5e6c07af3ebd8e38a4` |
| 317134.0 | cscg-qh10 | 00:21:17 | COMPLETED | 316110.0 | 261–280 | 66–70 | `78fb03c485804acc4e3106cfb7f2176703946588d73d0b0d24f6a77cd7eb65bb` |
| 317258.0 | cscg-qh04 | 00:25:05 | COMPLETED | 316254.0 | 281–320 | 71–80 | `c9e39ffb5a4e84e12764b2232ec85b0df2ea273d02b7007e1584028913e75950` |
| 317413.0 | cscg-qh17 | 00:23:08 | COMPLETED | 316254.0 | 321–360 | 81–90 | `2cc05334bab501622fc0802544fdd67edb8facc738eb834f38595859b8adc3de` |
| 317588.0 | cscg-qh04 | 00:25:06 | COMPLETED | 316254.0 | 361–400 | 91–100 | `57b730f0c685cadc8e2efd70c872c8a713017c2b56754645115c34bf335c424c` |
| 317709.0 | cscg-qh04 | 00:23:05 | FAILED | 316308.0 | 401–419 | 101–104 | `9f679640ee5aa36638b377866147c773f151d9e9000b0105a31c99fb19447f79` |
| 318329.0 | cscg-qh04 | 00:17:44 | COMPLETED | 316308.0 | 420 | — | `7cbadb1761f62a2aff0dc23c78bd85462db4f55431bb1c2e5b423a799c81600d` |
| 318404.0 | cscg-qh04 | 00:23:20 | COMPLETED | 316308.0 | 421–440 | 105–110 | `44fdbf489c9007c2bd4e87d7a08f0bec6d639be6cc5795697d7363826c08a05b` |
| 318451.0 | cscg-qh04 | 00:23:52 | COMPLETED | 316308.0 | 441–480 | 111–120 | `575070bcdba0b4c20deeaca07d7247073a2f850faf388c7a181949cc7e2f2f30` |
| 318515.0 | cscg-qh04 | 00:24:41 | COMPLETED | 316308.0 | 481–520 | 121–130 | `518834c394dbfe2878946e21d2db8c925a48925c8f6064c62bc38895a27f3167` |
| 318567.0 | cscg-qh04 | 00:24:26 | COMPLETED | 316377.0 | 521–560 | 131–140 | `85c0f75766dc114d1c36f3ed3112bab83d567d50ad44fc3c4791d7d3132cf6af` |
| 318618.0 | cscg-qh04 | 00:22:59 | FAILED | 316377.0 | 561–589 | 141–147 | `a4f26539e88d0ce7804ce70b089daa048b146ca06b71f6ff502e0f1c0615fbab` |
| 318800.0 | cscg-qh04 | 00:22:02 | COMPLETED | 316377.0 | 589–600 | 148–150 | `8239e2338332f8ebca1220cc2a310e520f02170f4b417cb804566484dd36cd0d` |
| 318828.0 | cscg-qh04 | 00:24:13 | COMPLETED | 316377.0 | 601–640 | 151–160 | `46ad9976a5343e58e357eee0b4dfe3d08cb57c2d908605a7cafb7f8bd268637f` |
| 318864.0 | cscg-qh04 | 00:28:54 | COMPLETED | 316449.0 | 641–760 | 161–190 | `b721f3021f0f68d98c6db27a2c40de870a39c4273b0ea7578489a5504643eb6b` |
| 318913.0 | cscg-qh09 | 00:25:12 | COMPLETED | 316449.0 | 761–800 | 191–200 | `272c8a7ae2b98e70adee28e3ee9eaf2dba6c98710990d7ad76d5c643dc50c25b` |
| 318942.0 | cscg-qh04 | 00:24:41 | COMPLETED | 316449.0 | 801–840 | 201–210 | `cff0dafca9d3f9c08c55a8e02b7de4ed2686d9d1a0501d3be3497d510d28f89a` |
| 318991.0 | cscg-qh04 | 00:29:20 | COMPLETED | 316449.0 | 841–960 | 211–240 | `4f7b094b77c1f30f4d2e9a0857646ccb078ccbce6719cfc7f741a465eb0eaae3` |
| 319050.0 | cscg-qh04 | 00:22:36 | COMPLETED | 316568.0 | 961–990 | 241–248 | `bee949e1f195f40fbe115a3e314e2a658a65950a78b1094b87ba74cecc7fa9ab` |
