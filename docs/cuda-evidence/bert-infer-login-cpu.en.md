# BERT classification on the Linux login-node CPU

The official BERT LoRA demo at Swift `88d72795` ran against Swift `ff512877` from separate native PyTorch and Jittor processes on `cscg-qh00`. Both processed all 1,000 examples from `DAMO_NLP/jd:cls#1000` with seed 42, then processed the two public text inputs. The device visibility assignment was set to an empty string. Both processes ran directly on the host with zero GPUs and two CPU threads each.

The two public inputs had identical token IDs, attention masks and predictions `[1, 0]`. The separate numerical probe recorded zero CUDA devices, Jittor CPU mode and an empty compatibility fallback ledger. Its maximum absolute logits difference was 0.00830926, within the existing `atol=0.08, rtol=0.02` comparator. Both runs used the existing model and adapter snapshots, and both downloaded dataset splits matched the recorded split hashes.

The whole-dataset run completed the Swift workflow. Logit comparison and the process-start diagnostic ledger cover the two public strings. The model loader requested BF16 on both sides. Jittor CPU used its generic matmul kernel on this host. The receipt records artifact hashes and versions.

[Machine-readable receipt](bert-infer-login-cpu.json)
