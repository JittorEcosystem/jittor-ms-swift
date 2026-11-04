# CUDA-33 LLaMAPro

Qwen2-0.5B FP32 public LLaMAPro adds two blocks to26 layers for three steps.288 old-block hashes remain unchanged; both new blocks receive gradients and updates. A fresh process reloads the adapter and generates four results.

Limited to the short-row candidate with actual corefa124/compatf829, not declared507742d. Training-jobFAILED is retained after a wrapper adapter-path check; independent reload passed without retraining.9/12 and10/12 new-block parameters changed, not every parameter. No quality, cross-backend parity, other-model, performance or multi-GPU claim.

[Exact configuration and artifact hashes](../../../../support/accepted-configurations.json). Source manifest: validation-manifest.json. Final wrapper491971f corrects paths/noninteractive inference to match tested reload55c03ba; training was not repeated.
