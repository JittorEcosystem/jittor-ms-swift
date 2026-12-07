# CUDA acceptance for the OCR Notebook

The pinned workflow used Qwen2-VL-2B-Instruct, `AI-ModelScope/LaTeX_OCR#20000`, seed 42, and the 1% validation split. Training retained BF16, 19,800 training rows, 200 validation rows, one LoRA epoch, an effective batch size of 16, rank 8, and alpha 32. Training step `244177.0` finished **1,238** optimizer updates and **25** evaluations. The final evaluation loss was `0.14497091`. [Pinned upstream notebooks](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr)

Inference step `244975.0` reloaded the final LoRA checkpoint in a fresh process and completed **10/10** streaming requests in the original validation order. All ten PNG files were readable. After whitespace removal, **3/10** predictions matched the dataset reference string. Both stages each used one RTX 4090 and recorded zero Jittor backend fallbacks. [Machine-readable receipt](ocr-notebook-cuda.json)

The task ran the training DataLoader in the trainer process, used a shape-independent CUDA linear path, and disabled checkpointing for the frozen vision tower while keeping language-model gradient checkpointing. After the memory failure, it restored the step-100 adapter, optimizer, scheduler, and RNG state with the original data cursor. Inference applied Swift’s reference-removal rule and task-local compatibility for loading LoRA and computing visual positions. [Reproduction entrypoint](../../tools/task_ocr_notebook_cuda/)

Acceptance covers the recorded task-local runtime, training, checkpoint reload, all ten Notebook predictions, and PNG outputs. The execution environment retains full logs and artifacts.
