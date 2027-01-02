# Left and right padding for Qwen2.5 news classification

CUDA v2 functional acceptance for [`tests/test_align/test_padding_side.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_padding_side.py#L32-L46) covers only the staged configuration below. The function runs two training calls and four inference calls. It counts exact response and label matches without an accuracy threshold. Each stage executed the corresponding upstream calls and scoring logic. The original single-process pytest failures remain recorded.

Each step used one RTX 4090. Both backends kept Qwen/Qwen2.5-0.5B-Instruct, damo/zh_cls_fudan-news#2000, seed 42, training length limit 8192, batch size four, four accumulation steps and one epoch. Native step 253397.0 finished the left side and ran out of memory on the right. Step 326508.0 recovered only the right side, projecting supervised positions during training. Jittor used the same projection for training and one thread for prefetch. Each side had 429 training microbatches and two evaluations of 49 batches each. Inputs, labels and masks matched the expected records for all 1,054 candidate batches. On each side of both backends, 336 LoRA tensors and both sets of Adam slots changed between updates 100 and 108. Every inference call used its corresponding step-108 adapter.

| Training padding | Inference batch limit | Native correct | Jittor correct | Different predictions | Jittor step |
|---|---:|---:|---:|---:|---|
| Left | 1 | 192 | 193 | 5 | 329671.0 |
| Left | 16 | 192 | 192 | 6 | 329925.0 |
| Right | 1 | 194 | 193 | 5 | 329902.0 |
| Right | 16 | 193 | 192 | 3 | 330128.0 |

Each group used 200 examples with identical ordered inputs and labels. All candidate answers belonged to the 18 classes. Of 890 evaluation targets at update 108, both backends got 884 correct on the left. On the right, native got 883 and Jittor got 882. See [per-class counts, disagreement indices, losses, state and digests](padding-llm-330128.json).

Candidate step 326570.0 timed out after update 99. Step 329671.0 finished left training and default inference. During the fifth batch at limit 16, cudaEventRecord reported an illegal address. This does not identify the first failing kernel. Step 329902.0 completed right training and default inference. Both batch-16 recoveries started from verified adapters. Only left-padded inference prefills over 8192 positions gathered valid rows for variable-length causal FlashAttention and scattered the results back. Five batches per side took this path at all 24 layers with unchanged KV lengths. Decoding stayed unchanged. Both the last recorded fallback count for 329671.0 and the counts for all three recovery steps were zero.

This records CUDA L1 and the training state observations above. Cross-backend gradient parity, independent training resumption and synchronized performance remain unverified. No additional level is awarded.
