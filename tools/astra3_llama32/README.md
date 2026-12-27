# Llama 3.2 1B template parity

This private-launcher profile applies to one Jittor CUDA case. Before importing
Jittor, source `profile.sh` with the full test node and model ID in its guard.
Step 311527.0 used the same environment setting in its isolated launch script.
The worker recorded the flag value 0. The configuration retained eager vLLM
0.29.0 with one sequence, prefix caching and asynchronous scheduling disabled.
It also retained the unfused metadata and idle-gather settings from 311348.0.

The optional observer records the first eight forward calls of each first turn.
The launcher writes the one-based request number to the private OUT/phase file.
Use `compare.py` on a private trace directory to compare scored calls and retain
unscored calls separately. The authoritative check is the original Swift/Jinja
response assertion in ff512877. These traces do not establish engine parity
with native PyTorch.
