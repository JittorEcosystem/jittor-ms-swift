# Qwen2-VL padding sides · CUDA L1

`tests/test_align/test_padding_side.py::test_mllm` ran at upstream `ff512877`. Native PyTorch 282726.0 and Jittor 325251.0 each used one RTX 4090. The [native and historical records](padding-mllm-282726.json) retain the 283017.0 inference crash. The new step ran the complete pytest independently of the resumed runs.

Jittor 2.0.2 and Transformers 5.7.0 used offline Qwen/Qwen2-VL-2B-Instruct and AI-ModelScope/LaTeX_OCR#2000. The test source digest matched before and after execution. One test passed in 7535.259 seconds with zero fallbacks before and after pytest. The sole warning reported prefetching by one worker thread instead of a subprocess. GPU memory peaked at 14688 MiB in two-second samples.

Each side trained for 124 steps. All 196 LoRA A and 196 B tensors per side changed between steps 100 and 124 and contained only finite values. Final left and right validation losses were 0.1776 and 0.1771 on native PyTorch and 0.1770 and 0.1767 on Jittor. The test loaded each final adapter for inference. It did not request optimizer restoration or resumed training.

Each side ran 20 examples at each batch limit, first 1 and then 16. The four candidate runs retained the same ordered image filenames, prompts and labels and produced nonempty responses. In the five official comparisons, native counts were 17, 15, 17, 16 and 16. Candidate counts were 14, 15, 20, 15 and 14. Responses 1 and 17 matched labels verbatim in each candidate run. The test prints within-backend agreement without a threshold. These counts do not measure OCR accuracy. Native per-item text was unavailable. Cross-backend response and gradient parity and performance remain unverified.

[Response hashes, checkpoint updates and training comparison](padding-mllm-325251.json)
