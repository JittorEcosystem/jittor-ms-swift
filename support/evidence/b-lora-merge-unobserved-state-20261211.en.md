# Group B LoRA merge: saved-state control without a training observer

Pinned MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` node `tests/export/test_quant.py::test_lora_merge_export_minimal` passed its original pytest in `255404.1` on one actual RTX 4090: 1 passed, 0 failed/error/skip. Both Job and original Step completed with exit 0. Original Qwen2-0.5B, Chinese Alpaca #20, two updates, batch/accumulation 1, save_steps 2, split .01, LoRA merge/export and inference max_batch_size 2 were retained. This function has no fixed-response, paired numerical or resume-training assertion.

The candidate is unpublished source tree `8e831399d3b3b4f240f81723b9c08f1807b4a418`, with loaded core `c617485b5dd077fc5172dcf8fc88263999b7b768abdbd14e2555a55aa5d73e2c` and zero fallbacks; it is not an installable release commit. The entry only routes exact private assets and verifies source, dependencies and device. No training observer, Python profile/trace hook or runtime math replacement was installed. All 77 archived files, totaling 1,058,926,177 bytes, passed individual SHA verification, including JUnit, adapter, complete merged weights, optimizer/scheduler/RNG and inference output. The one nonempty response contains 554 characters. Raw responses and large artifacts remain private.

After the original test exited, an independent restricted NumPy reader checked all 336 optimizer states at step 2. Both moment arrays were finite and nonzero for all 336 states; scheduler last_epoch=2, _step_count=3 and both final learning rates=0 agreed with trainer global_step=2. Payload SHA values remained unchanged. The historical `234003.0` checkpoint still records 330 states at step 2 and six at step 1. This gap did not recur in the current unobserved original control. Multiple repairs separate the historical and current source bundles, so this does not isolate the deferred DataLoader prefetch change or establish Native moment equality.

Only existing L1 is revalidated and the saved-state component is supplemented. Native `233605.0` and candidate `234003.0` L1 are not counted again; aggregate L1/L2/L3/L4 and whole-node totals remain unchanged. Numerical L2, resume-training L3, Torch file interoperability and default installation remain unaccepted. Failed step `255404.5` was a zero-GPU metadata query without device access; the original test succeeded. Producer sampling was then read without rerunning the test. See the [machine receipt](b-lora-merge-unobserved-state-20261211.json) and [validation summary](../../docs/validation-b-lora-merge-unobserved-state-20261211.en.md). [中文](b-lora-merge-unobserved-state-20261211.md).

## Separate two-step training comparison

The two processes used the SftArguments from the pinned test, Qwen2-0.5B, Chinese Alpaca #20, Transformers 4.56.2 and PEFT 0.17.1. PyTorch 280799.0 ran for 27 seconds on cscg-qh13. [Jittor 280803.0](https://github.com/King-Wood-Shen/jittor/commit/d3d164c798659cf342ec3d578a787483d8fe5630) ran for 1,617 seconds on cscg-qh04 including compilation. Each used one RTX 4090.

Both processes set the CUDA seed to 42 immediately before the first training step. The candidate copied the 336 initial trainable tensors and replayed both batches. The original IDs, labels and attention masks already matched before copying. All 4,399,104 trainable values matched at initialization. Both steps produced all 336 gradients and identical token accuracies, with no candidate fallback.

| Step | PyTorch loss | Jittor loss | Relative gradient error | Zero-mask differences | Relative parameter error after update |
|---|---|---|---|---|---|
| 1 | 0.99423546 | 0.99423546 | 2.463% | 4 | 0.118% |
| 2 | 2.07731032 | 2.07665801 | 5.153% | 6 | 0.142% |

Relative error is the Euclidean norm of the concatenated differences divided by the reference norm. All 672 saved optimizer moment arrays differed by slot at step two. Slot comparison alone does not verify parameter identity. This training diagnostic excludes merge, inference and resumption. L2 remains open.

| JSON | SHA-256 |
|---|---|
| PyTorch | `4190e07431cd0bc6d5c950fc02d969e2a41f8ed7d104c12c876baec4a534ca24` |
| Jittor | `f16970c80c69e4a6c1900ad682b0c7c8ebb6ef4cb14c35450f37d8e9808b7e6e` |
| Comparison | `25875fb6ceea02a095a67559e59354a62d2642387107a08638d17c05e2c1873b` |

## First backward pass with fixed initial weights and inputs

Jittor 2.0.2 (d52d5b4e8), Transformers 4.56.2 and PEFT 0.17.1 ran on one RTX 4090 in 285026.0 (cscg-qh04, physical GPU 1, 1507 seconds) with zero backend fallbacks. The replay loaded the 336 initial trainable tensors and first batch from 280799.0 and set the CUDA seed to 42 before the training step. Input IDs, labels and attention masks already matched before replacement. The sequence contained 140 tokens, with 93 contributing to the loss.

Both losses were 0.9942354559898376 and all 336 gradient tensors matched exactly. All 27 forward and backward arrays at the last layer’s V projection, MLP down projection and final normalization matched the native observations from 284034.0. This run stopped before the first optimizer update. The second batch, parameter updates and optimizer state still need verification. Training L2 remains open.

- 284034.0 JSON SHA-256 `a1e798f0d52834f6e85e9948b16b602d64c0bc0b9a2ee4baec5b122062aae15f`
- 285026.0 JSON SHA-256 `0ca04a86ffa2b53d529d312a075458ef68bd48adf2b116d8230877cd5ebbeb78`
