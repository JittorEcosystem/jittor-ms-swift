# DeepSeek-VL2 Tiny CUDA verification

The pinned Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` entry point `examples/models/deepseek_vl2/train.sh` trains BF16 LoRA for `deepseek-ai/deepseek-vl2-tiny` on the handwritten LaTeX OCR subset using one RTX 4090. The vision encoder and aligner are frozen. The independent reference uses PyTorch 2.11.0+cu130. Both environments use Transformers 4.41.2 and PEFT 0.11.1.

Native step `221762.0` on cscg-qh06 and Jittor step `223822.0` on cscg-qh09 completed three optimization steps, a 13-sample evaluation and checkpoint saving with exit code `0:0`. Both used the same initial LoRA weights and native sample order. Image, token, label and mask digests matched for all 48 microbatches. All 4,392 LoRA gradient tensor names matched at each step. Sampled gradient cosines were 0.9722–0.9800, and nonzero parameter-update cosines were 0.9017–0.9143. The first update was exactly zero on both sides because the initial learning rate was zero. Sampled frozen parameters remained unchanged.

The candidate preserves the worker argument and collates batches serially on the training thread to avoid sharing CUDA runtime state with background threads. Jittor FlashAttention runs the SigLIP attention call in BF16 and returns its output to the input device. The Softmax backward adapter aligns vector-load dtypes. Automatic graph replay and input reuse are disabled to avoid the observed indexing error.

## Complete training and independent reload

Full training step `223823.0` (cscg-qh09) finished the official one-epoch run with 1,249 optimizer updates on one RTX 4090. All 25 evaluation losses were finite. Final evaluation loss was 0.03508350, and the final LoRA checkpoint was archived. The combined job returned `1:0` when the later inference process hit a stopping-mask dtype error.

With the mask initializer fixed, `231253.0` (cscg-qh06) independently loaded the checkpoint on one RTX 4090, produced 8 nonempty image-conditioned predictions, and returned `0:0`. The receipt contains SHA-256 digests for the checkpoint archive and predictions.

[Machine-readable acceptance receipt](deepseek-vl2-official-cuda.json)

## Reproduction

Stage the pinned Swift checkout, the official DeepSeek-VL2 source and the Tiny weights. The receipt lists their identities. The reference environment uses PyTorch 2.11.0+cu130, Torchvision 0.26.0+cu130, FlashAttention 2.8.3 and xFormers 0.0.36. The candidate uses an isolated Jittor 2.0.2 CUDA 13 environment with the task patches and TensorBoardX 2.6.4 for real TensorBoard output.

Run `bash apply-runtime.sh STAGED_SITE_PACKAGES JITTOR_SOURCE` in the staged candidate environment. In a Python path entry that takes precedence, place `xformers/__init__.py` and `xformers/ops.py`, using the supplied `xformers_jittor.py` for the latter. Use `backend_fallback=error`, `JT_ASYNC_EXECUTION=0`, `auto_graph_replay=0` and `reuse_dying_inputs=0` in the candidate process. Compile the official CUDA FlashAttention source for BF16 head dimensions 64, 72, 96 and 128.

Run `bash run-official.sh SWIFT_CHECKOUT MODEL_DIR DEEPSEEK_VL2_CHECKOUT` from an isolated output directory. For the paired probe, set `DSVL2_PROBE_PLUGIN` to `parity.py`, share the `DSVL2_INITIAL` path, set `DSVL2_RUNTIME` to `native` or `jittor`, and use separate `DSVL2_TRACE` paths. Run `compare-parity.py NATIVE_TRACE JITTOR_TRACE` to compare inputs and numerics. Reload the final adapter in a separate Swift inference process at the same precision, save predictions for `AI-ModelScope/LaTeX_OCR:human_handwrite#8`, and run `check-reload.py` on that prediction file.

Before reloading, run `python patch-stopping.py STAGED_SITE_PACKAGES` so generation initializes the stopping mask as a boolean tensor. Extract the final checkpoint and run inference in a separate process.

    python -m swift.cli.main infer --model "$MODEL_DIR" --model_type deepseek_vl2 \
      --local_repo_path "$DEEPSEEK_VL2_CHECKOUT" --adapters "$FINAL_ADAPTER" \
      --torch_dtype bfloat16 --val_dataset 'AI-ModelScope/LaTeX_OCR:human_handwrite#8' \
      --max_new_tokens 128 --result_path "$PREDICTIONS"

[Reproduction tools](../../tools/task_deepseek_vl2_cuda) · [Pinned training entry point](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2/train.sh)
