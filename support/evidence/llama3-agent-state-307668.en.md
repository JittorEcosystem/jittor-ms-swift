# Llama-3.2-3B-Instruct · CUDA L2

`tests/test_align/test_template/test_agent.py::test_llama3` · `ff512877` · [L1 / L2](g-astra2-llama3-agent-l2-20261221.en.md) · [JSON](llama3-agent-state-307668.json)

- 307379.0 · cscg-qh10 · 1 × RTX 4090 · 00:00:28 · 0:0
- 307379.1 · cscg-qh10 · 1 × RTX 4090 · 00:07:06 · 0:0
- 307609.0 · cscg-qh04 · 1 × RTX 4090 · 00:00:56 · 0:0
- 307668.0 · cscg-qh06 · 1 × RTX 4090 · 00:07:16 · 0:0

The original two turns from 284173.0 and 286139.0 were retained. Rechecking the archived arrays confirmed exact token IDs and all 13,338,624 finite scores. The new runs only cover loaded state and rotary outputs.

Both steps in 307379 exited successfully, but the parent comparison failed. Of 255 state entries only the rotary frequency buffer differed, at index 32. The isolated candidate materializes both FP32 interpolation terms before adding them. Step 307609.0 matched all 254 parameters and the buffer in 307379.0 byte for byte in the state manifest. Step 307668.0 compared the original and corrected Transformers 4.48.3 rotary paths on CUDA over positions 0 through 405. All 51,968 BF16 sine and 51,968 cosine values matched exactly with no backend fallback. This establishes the scope of reuse for the original requests. No further generation, training or performance claim is included.
