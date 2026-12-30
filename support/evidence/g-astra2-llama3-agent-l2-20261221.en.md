# Llama-3.2-3B-Instruct · CUDA L2

`tests/test_align/test_template/test_agent.py::test_llama3` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff512877/tests/test_align/test_template/test_agent.py) · [JSON](g-astra2-llama3-agent-l2-20261221.json)

Native PyTorch 2.11.0+cu130 `284173.0` and candidate Jittor 2.0.2 `286139.0` each used one RTX 4090 and Transformers 4.48.3. Both verified nine files from the same model revision. Each JUnit report recorded one passing original case with no skips.

The two turns covered 26 and 78 generation steps. Input and generated token IDs matched. All 13,338,624 scores across 128,256 vocabulary entries per step were identical. Absolute and relative tolerances were both 0.01.

Step `286099.0` rebuilt and verified FlashAttention. All 21 file digests stayed unchanged across the candidate run, with 2,912 attention hits and zero backend fallbacks. This result covers only this configuration. The runs used separate nodes and do not establish performance parity.

[Same-GPU L4 measurements](g-astra2-llama3-agent-l4-20261221.en.md)
