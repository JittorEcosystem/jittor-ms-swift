# Qwen-VL-Chat · Jittor CUDA L1

## Second turn with scoped scalar indexing

The [second-turn record](qwen-vl-turn2-324833.json) complements the [original two-turn comparison](qwen-vl-turns-295410.json). Step 324833.0 reused the first answer from 299802.0 and passed the original image to the official `_infer_model` helper. All 303 input IDs matched independent native step 295410.0. The seed was 42, with a 128-token limit, temperature 0 and repetition penalty 1. One RTX 4090 on qh04 held all 853 parameter tensors. The fallback count was zero and Slurm reported 0:0.

Only the first forward of turn two used [integer scalar indexing from the personal branch](https://github.com/King-Wood-Shen/jittor/commit/1c1f04aecf0af4e713014da949a9e482b84afc2a) for tensors of shape 1 × 303 × 4096. The operator ran once and the original handler was restored. The answer correctly described a kitten illustration with gray stripes, large eyes and pink ears and nose. All 35 generated IDs and the entire answer matched the native run. The visual feature digest differed from 313979.0, so the evidence cannot isolate the effect of indexing alone.

CUDA v2 acceptance covers the public inference flow and answer quality only for this staged configuration. Earlier failures remain recorded. There was no pytest rerun. The case has no tensor comparison, training, recovery or performance requirement. This adds no L1 execution or L2 through L4 credit.

## Historical results

[tests/test_align/test_template/test_vision.py::test_qwen_vl](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

On 2026-12-24, step 299802.0 ran the original two-turn pytest on one RTX 4090 on qh04. JUnit recorded one pass in 698.924 seconds with zero errors, failures or skips. Pytest returned 0. All 853 parameter tensors were Jittor Vars, backend fallback counts stayed at zero and the test source digest remained unchanged.

**Slurm reported 1:0 for 299802.0.** After pytest finished, the outer collector rejected the empty image list. Its Session.get hook missed the model's requests.get call. The 303 original second-turn input IDs encoded the image URL.

On 2026-12-28, independent diagnostic step 313979.0 exited 0:0 on one RTX 4090 on qh04. It invoked only the official inference helper for turn two with the original first reply and cat image. It did not rerun turn one or pytest. All 303 first-forward IDs matched and the KV cache was initially empty. All 853 parameter tensors were Jittor CUDA Vars. The visual encoder returned a [1, 256, 4096] BF16 tensor on cuda:0. Backend fallback counts stayed at zero.

Both second turns returned “What is the purpose of the Python programming language?” This answer is unrelated to the image. The original test exercises inference without checking answer correctness. Functional L1 only. The two exit statuses remain separate. Semantic accuracy, numerical agreement and performance remain unverified.

Native step 295410.0 ran on one RTX 4090 on qh04 with PyTorch 2.11.0+cu130 and Transformers 4.48.3. JUnit passed and Slurm reported 0:0. Earlier collection attempts 295031.0 and 295348.0 retain their separate 1:0 exits.

The [two-turn comparison](qwen-vl-turns-295410.json) shows that 295410.0 and 299802.0 matched on all 20 prompt IDs, all 8 generated IDs and the decoded first reply. All 303 second-turn input IDs matched. The first generated ID differed immediately, 43288 on native and 3838 on Jittor. The outputs contained 35 and 11 IDs respectively, including end token 151645. Native and diagnostic step 313979.0 used the same image file. Matching file and token hashes leave visual embeddings and loaded model state unverified.

The [offline second-turn controls](qwen-vl-insertion-313979.json) used the original image, all 303 input IDs and their text embeddings from the checkpoint. Resizing, tensor conversion, normalization and BF16 input hashes matched. Interpolation differed at 6 of 1,703,936 vision input positions. All 4,194,304 pooling position values matched.

The write test kept the Swift clone hook and the model clone and used sentinel values for the visual vectors. With a scalar integer tensor `i`, assigning to `hidden_states[i][a+1:b]` wrote all 1,048,576 entries in [38, 294) on native and left the Jittor parent tensor unchanged. A single index operation or an integer batch index wrote every entry on both sides without changing any other positions. Both final reports were captured for all four controls. The local wrapper then failed on a read-only shell variable, leaving SSH exit codes unavailable. This CPU reproduction leaves the CUDA write and its effect on the answer unverified.

Qwen/Qwen-VL-Chat · SHA-256

- test_vision.py dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0
- cat.png c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da
- visual (FP32 bytes) ad60d3d8863395fa52603586187edbbcb15fb0773dfb5b92b5b5f559597e2d16
- model.sha256 e2785a423fb8583ab9821668c0327e0c6369d9f5d7aff92ecefbe4adbeab1751
- 299802.0/raw.log 8c031b1dffb7d5727df56b2c49f7e20159c5c57134b22f079285a744c42a31c4
- 299802.0/receipt.json 475f46636a31823137260e6758c9c7fd7252906c29b9b73970f8305b5d26da3b
- 299802.0/device 300c14a2a7c2170c63948b722fb14f1473b52618a61d3bd9c47f9d64120d0d0a
- 299802.0/step 447a963ac8c873c027036f28b5ab40f39e1c1a0caf3568fb28d0ddaf79befcd4
- 299802.0/cgroup ed0cacf8ab076337856c69f6fce645b4b27633fb75749ea7ab54fa24ce358dc9
- 299802.0/junit.xml ff5466c913734aae00793400f3519c37b7c1043b99eef3f756bcb4d251cf9759
- 313979.0/raw.log 73fcbae5fccb7c42a538eca1d0088a26edefdb9038a9da6ac63bff5f3cd1f45c
- 313979.0/receipt.json 8b9b05fcfd57f6cfe3b7a33427a05ef98010840ac9ddb3bb8c74c570eef489e7
- 313979.0/device f1d663b973b1ac8722deaea83b5906428ee3ea90323ce67d22dcc547b1f59ccb
- 313979.0/step fd0f3261397f1dd4add6d693badd3904ae73b6c7fc7c21f2b15c9bcf6f8ceda9
- 313979.0/cgroup b0b12ddfb422e763d6c11d61f5eb910927b958977ca07894d7d2e961612f9731
