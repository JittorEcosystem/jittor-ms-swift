# vLLM 0.29 isolated CUDA runners

These are test entry points for the original ff512877 nodes. They require a prepared, offline single-GPU environment. They do not include model weights, PyTorch, the Jittor backend or Slurm credentials. No runner assigns fixed-version or numerical acceptance.

Run each worker from its own directory with the local checkpoint at the original relative model ID, the original media file (cat.png or baby.mp4), SIDE set to native or candidate, S pointing to the original checkout and OUT pointing to a private evidence directory. Set VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1. Native runs use B_NATIVE_TORCH_ROOT. GPU runs require B_ALLOCATED_UUID matching the only CUDA device. Use worker.py --offline for asset and import checks before a GPU allocation.

* MiniCPM-V 2.5 restores the exact tokenizer.json BPE using a checkpoint-specific hash check. prompt_probe.py compares the full encoded prompt and special tokens with the Rust tokenizer and vLLM. The MLP projections use a 7 GiB weight offload budget.
* Omni candidate uses the same optional audio FA2 branch as the recorded native execution. scalar_wire.py exports zero-dimensional CPU booleans as bytes through a one-element view while keeping the original wire shape. The 9 GiB offload budget matches the native run. Use the recorded native result without rerunning it.
* audit_offload.py reads the private Slurm bundle for each numeric step. It checks the selected node, XML result, GPU allocation, identity, process checks and retained file hashes. It cannot establish score equivalence.
