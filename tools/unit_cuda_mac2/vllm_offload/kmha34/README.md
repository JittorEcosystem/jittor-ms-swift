# Kimi-VL-A3B-Instruct candidate

Use the parent offline setup with the local asset at moonshotai/Kimi-VL-A3B-Instruct, cat.png and SIDE=candidate. Before import set VLLM_MLA_DISABLE=1, VLLM_USE_FUSED_MOE_GROUPED_TOPK=0, VLLM_KV_CACHE_LAYOUT=LBHNC and VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1. The worker selects TRITON_ATTN and preserves BF16, the 4096-token cap, 0.6 GPU memory fraction and 23 GiB expert offload setting. This profile expands latent keys and values using vLLM's DeepseekV2Attention. It does not implement the compressed MLA cache binding.

Run worker.py --offline without visible GPUs. layout_probe.py --offline isolates the original forward method's Q/K writes and V padding with synthetic projections and an identity attention stub. Its result is a layout check only. Use worker.py for the original test on one allocated CUDA device. Check the original JUnit, response, worker receipts and device logs before making a functional claim.
