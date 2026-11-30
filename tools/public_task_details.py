"""Small whitelist of public, task-local adapted execution summaries."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('model', 'input', 'precision', 'version', 'reference', 'tool',
          'result', 'levels', 'limit')
ENGLISH = {
    'qwen3-demo-embedding-vl': (
        'Qwen3-VL-Embedding-2B',
        'Original text and text-with-JPEG requests, two 2048-dimensional embeddings',
        'BF16, FlashAttention 2, one RTX 4090',
        'Pinned Swift ff512877, Transformers 4.57.6, task-local Jittor 2.0.2, CUDA 13',
        'Independent native PyTorch CUDA, cosine 0.999321, max abs 0.003174, score abs 0.008539',
        'Pinned demo_embedding.py entry run_qwen3_vl_emb. Execution details in the linked evidence',
        'Single-GPU CUDA exited zero with the vector and original dot-product assertions passed',
        'L1, L2 and L4 passed. L3 is inapplicable to stateless inference',
        'Scope covers the recorded original inputs, model, precision and task-local runtime',
    ),
    'qwen3-demo-embedding-text': (
        'Qwen3-Embedding-4B',
        'Original capital-of-China query and passage, two 2560-dimensional embeddings',
        'FP16, FlashAttention 2, one RTX 4090',
        'Pinned Swift ff512877, Transformers 4.57.6, task-local Jittor 2.0.2, CUDA 13',
        'Independent native PyTorch CUDA, cosine 0.999997, max abs 0.000427, score abs 0.000600',
        'Pinned demo_embedding.py entry run_qwen3_emb. Execution details in the linked evidence',
        'Single-GPU CUDA exited zero with the vector and original dot-product assertions passed',
        'L1, L2 and L4 passed. L3 is inapplicable to stateless inference',
        'Scope covers the recorded original inputs, model, precision and task-local runtime',
    ),
    'phi4-tuner-cuda': (
        'Phi-4-multimodal-instruct',
        'Official handwritten LaTeX OCR, DummyTuner, 16 microbatches per update, four workers',
        'BF16 on one RTX 4090',
        'Swift ff512877, Jittor 01d73a11 with the task patch, CUDA 13',
        'Independent PyTorch with frozen tolerances for 32 gradients, 32 AdamW updates and final evaluation',
        'Pinned tuner_phi4_mm.sh continued from checkpoint 200',
        'Step 1249 completed with zero CUDA fallbacks',
        'Training, numerical and resume gates passed with timing and peak memory recorded',
        'Scope covers the selected single-GPU configuration'),
    'loss-scale-cuda': (
        'Qwen2.5-7B-Instruct',
        'swift/self-cognition#1000, LoRA rank 8 and 16 microbatches per update',
        'BF16 on one RTX 4090',
        'Swift ff512877, Jittor cb4804ae with the task patch',
        'Independent PyTorch with frozen tolerances for 16 losses, 392 gradients and 392 updates',
        'Pinned loss_scale.sh and fresh-process resume',
        'All 63 steps completed with zero CUDA fallbacks',
        'Training, numerical and resume gates passed with timing and peak memory recorded',
        'Scope covers the selected single-GPU configuration'),
    'qwen3-reasoning-parser-201895': (
        'Qwen3-8B',
        'Original non-streaming comparison and streaming addition prompts with thinking enabled',
        'BF16 on one RTX 4090',
        'Swift ff512877, vLLM 0.11.0, Jittor 77f8514f7',
        'Independent native PyTorch 2.8.0 and vLLM 0.11.0, checking answers, reasoning channels and completion',
        'Published run.sh executed the unchanged official script; see the evidence page for the recipe',
        'Both prompts passed, exit 0, zero operator backend fallbacks and 8,598 CUDA Graph replays',
        'Workflow and task quality passed. Training and resume do not apply to stateless inference. Performance unmeasured',
        'Scope is the selected single-GPU recipe and task-local versions. Default installation and other configurations remain unverified'),
    'sglang-tp-201477': (
        'Qwen3-8B',
        '2000 Chinese Alpaca GPT-4 validation requests, 8192-token context, 2048-token generation limit',
        'BF16 on two RTX 4090 GPUs',
        'Swift ff512877, Jittor and compatibility runtime 2.0.2 with CUDA 13.0, SGLang 0.4.6',
        'Native PyTorch two-GPU control, with 2000 nonempty replies per backend and identical ordered inputs and labels',
        'Build and check the SM89 kernel in the same Slurm step, then run the official tp.sh',
        'Both TP ranks completed, Jittor returned 2000 nonempty responses and the step exited zero',
        'Selected CUDA two-GPU TP workflow and input equality passed',
        'Scope is the adapted run. Sampled text equality and performance have separate validation scopes'),
    'sglang-demo-201406': (
        'Qwen2.5-1.5B-Instruct',
        'Official interactive Who are you? prompt with streaming and a 2048-token limit',
        'BF16 on one RTX 4090',
        'Swift ff512877, Jittor and compatibility runtime 2.0.2 with CUDA 13.0, SGLang 0.4.6',
        'Single-GPU native PyTorch control, with a nonempty streamed reply in each functional run',
        'Build and check the SM89 kernel in the same Slurm step, then run the official demo.sh',
        'The formal single-GPU step completed with a nonempty streamed reply from the original model and exit 0',
        'Selected CUDA streaming workflow passed functional acceptance',
        'Scope is the adapted single-GPU configuration. TP, default pins and performance have separate validation scopes'),
    'merge-lora-simpo-cuda': (
        'Qwen2-0.5B with a four-step SimPO LoRA checkpoint',
        'Original merge_lora.sh export with checkpoint placeholder resolved; one two-token fresh-reload input',
        'FP32 eager, one NVIDIA CUDA GPU used by the program',
        'Fixed official Swift ff512877; Jittor and compatibility core 507742d in an isolated task runtime',
        'Adapter versus merged CUDA logits: maximum absolute error 2.22e-5 <= 3e-4, maximum relative error 2.11e-5 <= 1e-3; top-one equal',
        'Public swift export --adapters $ADAPTER_DIR --merge_lora true, then fresh-process CUDA reload and inference',
        'Export, CUDA reload and enclosing program exited zero; merged artifact persisted, CUDA tensors and parameters were observed, fallback stayed zero',
        'Selected fixed-link CUDA merge case passed; training state not applicable and performance not measured',
        'Only the selected local checkpoint and input were checked. Prior cache-guard failures and separate CPU and historical CUDA records remain'),
    'transformers-bert-official-cuda': (
        'BERT classifier with the original swift/test_bert adapter',
        'Original bert.sh inputs: two Chinese classification strings; expected labels 1, 0',
        'BF16 model on one NVIDIA CUDA GPU',
        'Fixed official Swift ff512877; task-local Jittor compatibility runtime',
        'Both original labels matched in order; independent same-invocation logit parity was not measured',
        'Original swift infer --adapters swift/test_bert --truncation_strategy right --max_length 512',
        'Public CLI, two model outputs and runner exited zero; actual CUDA and no swallowed fallback verified',
        'Fixed bert.sh functional case passed; numerical L2 and performance not claimed, inference training state not applicable',
        'Five other scripts in the linked directory remain unverified; prior Qwen2.5 FP32 record is separate'),
    'merge-lora-simpo-cpu': (
        'Qwen2-0.5B with a four-step SimPO LoRA checkpoint',
        'Original merge_lora.sh export with checkpoint placeholder resolved; one two-token reload input',
        'FP32 CPU; program GPUs zero',
        'Fixed official Swift ff512877; selected local checkpoint and task-local CPU runtime',
        'Adapter versus merged fresh-process logits: maximum absolute error 2.10e-5 <= 3e-4, maximum relative error 1.86e-5 <= 1e-3; top-one equal',
        'Public swift export --adapters $ADAPTER_DIR --merge_lora true, then fresh-process merged-model inference',
        'Export, reload and enclosing program exited zero; merged artifact persisted and remained usable',
        'Selected CPU merge and reload passed; no CUDA or performance result claimed',
        'An earlier CUDA attempt failed before export; the historical CUDA configuration uses different source and adapter'),
    'eval-llm-gsm8k100-two-backends': (
        'Qwen/Qwen2.5-1.5B-Instruct',
        'OpenCompass GSM8K, 100 predictions per backend',
        'BF16, one NVIDIA CUDA GPU per backend',
        'Unchanged official scripts at Swift ff512877; tested task-local adapted Swift snapshot; isolated SGLang 0.5.9 dependency patch for that backend',
        'Each public workflow produced 100 predictions and an accuracy of 59.00. Exact-token parity and extra sample analysis are outside the fixed scripts.',
        'Original vllm.sh and sglang.sh each invoke swift eval --model Qwen/Qwen2.5-1.5B-Instruct --eval_backend OpenCompass --infer_backend BACKEND --eval_limit 100 --eval_dataset gsm8k; local asset resolution and runtime preparation are described in the evidence page',
        'vLLM Swift child exited zero; its enclosing receipt failed at a numeric-string parser. Patched SGLang workflow exited zero with fallback 0. Both generated 100 predictions and readable metrics; earlier unpatched failure retained.',
        'Fixed linked workflows pass at these two selected CUDA runtime configurations; no training state applies; no public performance claim',
        'The adapted Swift runtime and SGLang dependency patch are not unchanged repository default pins. The vLLM enclosing step remains failed; earlier SGLang failures and all raw evidence remain preserved privately'),
    'grounding-animal-qwen25-vl': (
        'Qwen2.5-VL-7B-Instruct with swift/test_grounding adapter',
        'Original animal.png, Task: Object Detection; four sheep boxes in a 1036×756 image',
        'BF16 CUDA',
        'Pinned official Swift ff512877 with a task-local Swift adapter-loader fix and Jittor Conv3d dtype fix; both personal source branches delivered',
        'Independent native PyTorch on the same original model, adapter and image; four matched sheep boxes, minimum IoU 0.9954 and maximum coordinate difference 1 pixel; required IoU ≥ 0.95 and error ≤ max(2 pixels, 0.2% of side)',
        'Original unmodified examples/infer/demo_grounding.py under a task-local runner with one CUDA GPU; exact machine-specific launcher retained privately',
        'Completed original CUDA invocation exited 0; four boxes and image assertions passed, fallback 0. A separate optional extension was stopped after its original-image stage; its outer exit is not counted as a pass',
        'Fixed linked example: L1 and geometric L2 passed, inference L3 not applicable, legacy workflow L4 passed; public performance not claimed',
        'Only this original image, model and adapter on task-local patched runtime. earlier exact-output failure and stopped optional extension remain visible; repository default runtime and other images are unverified'),
    'eval-url-gsm8k-qwen25-l2': (
        'Qwen2.5-0.5B-Instruct', 'Two fixed public GSM8K prompts encoded with the Swift qwen2_5 template',
        'BF16', 'Selected Swift ff512877 / 4.5.2; task-local Jittor core/compat, not repository default pins; independent native PyTorch 2.11 CUDA',
        'Independent native PyTorch on the same token IDs, attention masks and weights; all logits and argmax positions exactly matched on both prompts under unchanged atol=rtol=0.01',
        'Task-local l2_official_qwen25_r105.py comparison via the actual Slurm shell runner; machine-specific full invocation retained outside this repository',
        'Candidate, native reference and comparison exited 0; both prompts passed, zero failed or skipped; fallback 0',
        'Bounded L2 for two selected inputs only; L3 does not apply to inference-only comparison',
        'The full official eval.sh and demo.py ARC workflows remain open; earlier failed attempts are preserved. This does not certify the full support row or default core/compat pins'),
    'lora-tiny-save-reload': (
        'synthetic tiny Llama', 'Save and reload in an independent process; input details pending',
        'FP32', 'Swift ff512877; exact tested Jittor/compat versions pending',
        'Independent native PyTorch; 183 cross-backend arrays, maximum difference 9.54e-7; original tolerance pending',
        'Public LoRA save/reload test; original node ID and complete CLI pending',
        '13 checks passed for this selected configuration',
        'Bounded L1/L2/L3 record; performance unverified',
        'Does not cover the complete official task, current default pins, other models or precisions; original command pending'),
    'lora-qwen-neftune': (
        'Qwen2-0.5B', 'Three LoRA + NEFTune steps with matched noise', 'FP32',
        'Swift ff512877; other tested versions pending',
        'Independent same-noise comparison; 5727 checks without failure, 336 updated tensors; threshold pending',
        'Original runner, node ID and complete CLI pending',
        'Selected three-step configuration passed; no full formal-task acceptance',
        'Bounded L1/L2/L3 record; performance unverified',
        'Other noise, reload, models, precisions and multi-GPU untested; current default pins not implied'),
    'adapter-qwen-downstream': (
        'Qwen2-0.5B', 'Local Adapter activation, save and independent CUDA reload; input data supplied separately',
        'FP32', 'Swift ff512877 / 4.5.2; Jittor 2.0.2; tested core/compat identity in earlier public record',
        'Saved adapter versus independent CUDA reload; allclose(atol=rtol=1e-5)',
        'tests/test_adapter_tuner_cuda_integration.py::test_qwen2_adapter_activation_and_saved_state_reuse; original launcher bash run_activation_cuda.sh; complete environment and CLI pending',
        'Eight independent runs, each 1 passed, 0 failed, 0 skipped; fallback 0',
        'Bounded downstream L1/L3; independent numerical oracle and performance unverified',
        'Unchanged upstream Adapter/LLaMAPro suite was not directly run; formal task count unchanged'),
    'infer-local-dataset-stream': (
        'Qwen2.5-1.5B', 'Two local dataset rows, stream=true; Arrow user message has role/content/loss/loss_scale',
        'FP32', 'Swift ff512877; tested Jittor/compat versions pending',
        'No independent native numerical oracle; CLI and CUDA execution assertions only',
        'tests/test_public_swift_infer_local_dataset_cuda.py::test_public_swift_infer_stream_two_local_dataset_rows_cuda; observed swift infer --val_dataset --stream true flags; full parameters and paths pending',
        'Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0',
        'Bounded adapted L1; L2/L3/L4 unverified',
        'Original remote Qwen2-7B/Alpaca node, other engines and answer quality untested'),
    'transformers-selected-fp32': (
        'Qwen2.5-1.5B', 'Selected single-GPU generation and KV; input and original node ID pending',
        'FP32', 'Swift ff512877; tested core/compat versions pending',
        '232/232 cross-backend arrays compared; original tolerance pending',
        'Original test tool and complete command pending',
        'Bounded FP32 inference/KV record passed',
        'Bounded L1/L2 record; training and performance not claimed',
        'Other inference engines, models, precisions and current default pins not implied'),
    'pretrain-qwen-one-step': (
        'Qwen2-0.5B', 'Four local rows, one optimizer update, 78 full-token labels',
        'FP32', 'Swift 3a2aced / 4.5.2; tested Jittor/compat versions pending',
        'Finite nonzero LoRA gradient/update, frozen base and independent CUDA checkpoint reload; numerical oracle pending',
        'tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_one_step_cuda_checkpoint_reload; full original CLI pending',
        'Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0',
        'Bounded adapted L1/L3; L2/L4 unverified',
        'Original larger model, BF16, multi-GPU and remote data untested; original official node did not pass here'),
    'gkd-qwen-two-modes': (
        'Qwen2-0.5B', 'Four offline text rows, batch 1, length 128, generation cap 32; full-vocab and top-k16 each one step',
        'FP32', 'Swift ff512877; tested core/compat versions pending',
        'Distinct teacher model; finite nonzero loss/gradient/update, frozen base and independent CUDA reload; numerical tolerance pending',
        'tools/test_public_swift_gkd_cuda.py::test_public_swift_gkd_full_vocab_and_topk_cuda; full original CLI pending',
        'Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0',
        'Bounded adapted L1/L3; L2/L4 unverified',
        'Original upstream GKD node not directly run; vLLM, remote data and whole formal task unverified'),
    'dft-qwen-four-step': (
        'Qwen2-0.5B', 'Public Swift full SFT, enable_dft_loss=True, four optimizer steps',
        'BF16', 'Swift ff512877; tested core/compat versions pending',
        'Four DFT branch events, maximum difference 5.22e-8; four nonzero gradients and independent checkpoint-4 reload; original tolerance pending',
        'Task-local strict pytest; original node ID and complete CLI pending',
        'JUnit 1 passed, 0 failed, 0 skipped; fallback 0',
        'Bounded adapted L1/L2/L3; L4 unverified',
        'Original Math-1.5B/Numina/80GB recipe and multi-GPU untested'),
    'pretrain-qwen-fp16-scaler': (
        'Qwen2-0.5B', 'Four public Q/A rows, FP32 weights with FP16 autocast; eight optimizer attempts',
        'FP16', 'Swift 3a2aced / 4.5.2; Jittor 2.0.2; tested core/compat versions pending',
        'Three actual overflow skips followed by five nonzero LoRA updates and independent CUDA checkpoint reload; independent numerical oracle pending',
        'tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_fp16_default_scaler_cuda_checkpoint_reload; full original CLI pending',
        'Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0',
        'Bounded adapted L1/L3; L2/L4 unverified',
        'Original upstream pretraining node was not directly run; relocated repository script not yet GPU revalidated; other models, precisions and multi-GPU untested'),
    'deploy-infer-batch': (
        'Qwen2.5-1.5B', 'Two independent HTTP POST /infer/ requests, eight completion tokens each; stream=true returned expected HTTP 400',
        'FP32', 'Swift ff512877; tested core/compat versions pending',
        'Two nonempty responses with distinct IDs; no independent native numerical oracle',
        'test_public_swift_deploy_infer_batch_endpoint_cuda; direct official swift/cli/deploy.py to deploy_main; complete original CLI pending',
        'Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0',
        'Bounded adapted L1; L2/L3/L4 unverified',
        'Outer swift dispatcher, streaming generation, server concurrency, other engines and answer quality untested; earlier failure preserved'),
    'cpo-qwen2-four-step': (
        'Qwen2-0.5B', 'Four local preference rows; public CPO sigmoid CLI, partial run and resume to four steps',
        'FP32', 'Swift ff512877; Jittor/compat 507742d; selected one-GPU CUDA runtime',
        'Independent native PyTorch on the captured first batch, with public CPO dropout disabled; chosen/rejected logits, loss and 96 clipped LoRA gradients within unchanged atol=0.002, rtol=0.01',
        'Public swift rlhf CPO partial/resume CLI; task-local independent Torch oracle; complete original machine-specific commands are retained privately',
        'Both public CLI subprocesses exited 0; corrected independent Torch oracle exited 0; the enclosing earlier step failed at the old oracle and remains failed; fallback 0',
        'Bounded adapted L1/L2/L3/L4 for this selected configuration only',
        'The original 7B, BF16, two-GPU DeepSpeed and remote dataset recipe is untested; this does not certify the full official task'),
    'simpo-qwen2-four-step': (
        'Qwen2-0.5B', 'Four local preference rows; public SimPO-routed CLI, partial run and resume to four steps',
        'FP32', 'Swift ff512877; Jittor/compat 507742d; selected one-GPU CUDA runtime',
        'Independent native PyTorch on the captured first batch; SimPO beta 2 gamma 1 average-logprob margin plus public-default cpo_alpha 1 chosen NLL; logits, loss and 96 clipped LoRA gradients within unchanged atol=0.002, rtol=0.01',
        'Public swift rlhf SimPO-routed partial/resume CLI; task-local independent Torch oracle; complete original machine-specific commands are retained privately',
        'Both public CLI subprocesses and independent Torch oracle exited 0; earlier preflight exit 2 preserved; fallback 0',
        'Bounded adapted L1/L2/L3/L4 for this selected configuration only',
        'Pure cpo_alpha 0 SimPO and the original 3B, BF16, two-GPU DeepSpeed and remote dataset recipe are untested; this does not certify the full official task'),
    'seq-cls-http-qwen2': (
        'local Qwen2 sequence classifier', 'Local checkpoint-8, two labels, maximum length 64, eight sequential HTTP requests',
        'FP32', 'Public example source 88d72795; tested Swift 4.6.0.dev0; earlier than current pins',
        'Eight HTTP predictions matched direct inference through the same Swift TransformersEngine and checkpoint; independent native PyTorch L2 is pending',
        'Public swift deploy health, model-list and chat-completions HTTP endpoints; task-local pytest; complete machine-specific command retained privately',
        'Selected configuration: 1 passed, 0 failed, 0 skipped, exit 0; fallback 0; earlier failure retained',
        'Bounded L1/L4 pass; L2 not established; L3 not applicable to inference',
        'Current default pins, original recipe, external ingress, vLLM, other models and classification accuracy are unverified'),
    'seq-cls-official-qwen2': (
        'Local Qwen2 sequence-classification checkpoint with two labels',
        'The fixed public server.sh and client.py entrypoints, each with the original messages and only the checkpoint placeholder resolved',
        'FP32 CUDA',
        'Pinned official Swift ff512877; task-local Jittor adapter revision aebf8f4 on the personal source branch; vLLM V1',
        'Independent native PyTorch CUDA on the same checkpoint and actual token IDs, using the vLLM LAST pooling position: both entrypoints have maximum absolute logit difference 0.0218987 <= 0.05, relative L2 0.00425415 <= 0.02, and the same label 1',
        'Original swift deploy server.sh and original client.py run_deploy entrypoints; only the checkpoint placeholder resolves to a local model directory; machine-specific orchestration is retained privately',
        'Both fixed linked entrypoints exited 0 on one CUDA GPU; 2 passed, 0 failed, 0 skipped; fallback stayed 0',
        'Fixed linked workflow: L1, independent numerical L2, and legacy workflow L4 passed; inference L3 not applicable; public performance not measured',
        'Only this checkpoint, FP32, messages and task-local runtime. Earlier unadapted FlexAttention/FX failure and mismatched default non-PAD pooling comparison remain failures; other checkpoints, explicit backend choices and repository default integrated runtime are unverified'),
    'agent-deploy-214691': (
        'Qwen2.5-7B-Instruct',
        'Official Beijing weather prompt, Hermes, 8192-token context, two requests per response mode',
        'BF16 on one RTX 4090',
        'Swift ff512877, Jittor and compat 2.0.2, jittor-vLLM 2.0.0.dev6, vLLM 0.29.0',
        'Independent PyTorch 2.11.0 and vLLM 0.21.0; identical tool and arguments, matching weather facts',
        'Pinned server.sh and the published structured tool round-trip client; native also executed the original client.py',
        'Both processes exited zero; one Jittor CUDA worker processed all four candidate requests with zero fallbacks',
        'The selected HTTP workflow and semantic comparison passed; training and resume do not apply to stateless inference',
        'Limited to this single-GPU tool-call configuration; logits, concurrency, performance and default pins remain unverified',
    ),
    'bert-deploy-local': (
        'Local Chinese BERT classifier and swift/test_bert adapter',
        'Two public Chinese texts through the original Swift BERT service and a separate InferClient process',
        'BF16',
        'Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2; repository default installed stack not implied',
        'Independent native Torch 2.11 CUDA logits comparison reused the same model, adapter, tokenizer, BF16 and two texts: matching tokens, masks and labels; max absolute difference 0.01416786 under the original atol 0.08 and rtol 0.02. The service HTTP endpoint returns labels only',
        'Original server.sh and client.py; task-local test_public_bert_deploy_cuda.py::test_public_bert_cli_http; full machine-specific command retained privately',
        'Selected one-GPU CUDA regression: JUnit 1 passed, 0 failed, 0 skipped; exit 0; fallback 0',
        'Bounded L1/L2/L4 for this configuration; L2 comes from a separate same-asset inference run, not HTTP logits; L3 not applicable to a stateless service',
        'The fixed linked server.sh and client.py workflow is complete at this selected configuration under applicable L1/L2/L4; two earlier failures remain recorded. Other models, inputs, precisions, engines and the repository default Jittor/compat pins are unverified'),
    'app-qwen2-loopback': (
        'Qwen2-0.5B', 'One local prompt; public swift app --base_url connected to a local streaming service; max_new_tokens=8',
        'Tested effective precision pending public evidence', 'Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2 runtime; current default pins not implied',
        'Nonempty streaming response, server-side CUDA and fallback 0 established; no independent PyTorch numerical comparison',
        'Public swift app --base_url; task-local test_swift_app_local::test_swift_app_loopback_chat; full original machine-specific command retained privately',
        'One local Gradio/HTTP loopback: JUnit 1 passed, 0 failed, 0 skipped; process exit 0; fallback 0',
        'Bounded L1/L4 for this selected configuration; L2 not established; L3 not applicable to inference',
        'Local Qwen2-0.5B streaming only; a later Qwen2.5 attempt failed before service, and denied execution requests remain denied; external ingress, other models and full-task acceptance unverified'),
    'sampler-distill-qwen2-local': (
        'local Qwen2 approximately 0.5B causal language model', 'Eight local arithmetic rows, two candidates each; local teacher service, MathORM, client engine, no Ray',
        'Teacher service FP32; effective sampling-side precision pending public evidence', 'Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2 runtime; current default installed stack not implied',
        'Eight output rows with generation and ORM events per row; no independent PyTorch numerical reference or answer-quality check',
        'Task-local pytest called public Swift SamplingArguments/sampling_main/DistillSampler and launched a local swift deploy teacher; full original machine-specific command retained privately',
        'Selected one-GPU regression JUnit 1 passed, 0 failed, 0 skipped, process exit 0, fallback 0',
        'Bounded L1/L4 for the public Swift sampling API; L2 not established; L3 not applicable to read-only sampling',
        'Original four-GPU Ray/cloud, remote competition_math, PRM and math answer quality untested; original full example and upstream tests not executed; no full formal-task pass increment'),
    'sampler-sample-qwen2': (
        'Qwen2-0.5B', 'Two local prompts, two samples each, four JSONL rows; Transformers sampler',
        'FP32', 'Official example index ff512877; tested Swift 4.5.2; downstream source alignment with current pins pending',
        'Original user text and output structure assertions; no independent native PyTorch numerical reference or generation quality check',
        'Task-local pytest directly invoked SwiftSampling.main to VanillaSampler to TransformersEngine; not the original public shell/CLI; complete machine-specific command retained privately',
        'Selected configuration: 1 passed, 0 failed, 0 skipped, exit 0; four JSONL rows; fallback 0',
        'Bounded L1 pass; L2 not established; L3 not applicable to inference; original public CLI L4 not established',
        'Original four-rank vLLM, Qwen2.5-VL-3B, remote data, PRM/ORM and semantic quality are untested; no full-task formal-pass increment'),
    'reranker-qwen3-text': (
        'Original public Qwen3-Reranker-4B weights',
        'One fixed query/document from the official text function, 85 encoded tokens; local weights path only replaces remote model ID',
        'FP16', 'Swift ff512877 / 4.5.2; task-local Jittor/compat 507742d; independent PyTorch 2.11 CPU reference',
        'Independent native PyTorch CPU score 0.9982008934 versus CUDA 0.9982177615; absolute difference 0.0000168681 <= 0.005',
        'Pinned run_qwen3_reranker public function with verified local public weights and explicit qwen3_reranker type for path disambiguation; task-local launcher and full machine command retained privately',
        'Selected one-GPU CUDA candidate and independent CPU reference both exited zero; fallback 0; earlier startup failures retained',
        'Bounded L1/L2/L4 for the original Qwen3 text recipe; L3 not applicable without training state',
        'One text input only; the text function is commented out in the default file but was invoked separately. The flash_attention_2 API uses a task-local math backend; other inputs, native fused FA2 and broader core checks are outside this acceptance'),
    'reranker-qwen3-vl-visual': (
        'Original public Qwen3-VL-Reranker-2B weights and official image',
        'One multimodal input from the pinned run_qwen3_vl_reranker function; candidate and reference use the same tensors',
        'BF16', 'Swift ff512877 / 4.5.2; Jittor/compat source 1d45b307; independent PyTorch 2.11 CUDA eager reference',
        'Independent native PyTorch CUDA eager score 0.7772998800 versus adapted 0.7742131352; absolute difference 0.0030867457 <= 0.01',
        'Pinned run_qwen3_vl_reranker function with verified local public weights and official image; task-local math attention compatibility and machine-specific launcher retained privately',
        'One-GPU CUDA visual function and independent native CUDA eager reference both exited zero; fallback 0; earlier GQA/import and SDPA numerical failures retained',
        'Bounded L1/L2/L4 for one original Qwen3-VL visual input; L3 not applicable without training state',
        'One multimodal input only; this is the default function when the fixed file runs directly. The flash_attention_2 API uses a task-local math backend, without a native fused FA2 claim. A native SDPA comparison exceeded the 0.01 tolerance; independent eager passed without changing it. Other inputs and broader core checks are outside this acceptance'),
    'custom-qwen2-bounded': ('Qwen2-0.5B local substitute', 'Task-local custom model, dataset and template; three training updates, checkpoint reload and two resumed updates', 'FP32', 'Swift ff512877 / 4.5.2; task-local runtime, not repository default pins', 'Independent native comparison with matched dropout: loss and logits under 0.005, two gradients under 0.02; observed scaled errors at most 3.03e-6', 'Public Swift sft CLI via a task-local runner; strict test_public_custom_cuda.py::test_custom_public_cli_checkpoint_cuda; machine-specific command private', 'One selected CUDA test passed, zero failed or skipped, exit 0 and fallback 0; fresh-process reload passed', 'Substitute configuration L1/L2/L3/L4 passed; not an original official recipe', 'Original dataset.py passed separately on CPU; seven other official cases remain unverified. Earlier and later failures retained'),
    'agent-demo-qwen25-direct': ('Local Qwen2.5-1.5B-Instruct substitute', 'Fixed Beijing weather-tool request and response; infer and infer_stream functions', 'FP32', 'Official Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2 and core 507742d', 'Tool name, arguments and local response asserted; independent native numerical logits absent; L2 open', 'Pinned demo_agent.py direct functions via task-local test_agent_demo_local.py::test_agent_weather_tool_both_modes; full machine command private', 'One selected CUDA test passed, zero failed or skipped, exit 0, fallback 0; four tool interactions', 'L1/L4 bounded pass; L2 pending; L3 not applicable to inference-only function', 'Original larger model, HTTP deployment, live tools and other locations unverified; earlier L2 gap retained'),
    'embedding-infer-qwen2-text': ('Qwen2-0.5B local embedding checkpoint substituted for original Qwen3-Embedding-4B', 'Two fixed public text inputs through run_qwen3_emb; two finite 896-dimensional embeddings', 'FP32 eager; original example FP16 and flash_attention_2', 'Public demo file matches ff512877, but tested installed Swift source is earlier 88d72795; task-local runtime', 'Fresh-engine and direct same-Swift-TransformersEngine comparisons had zero difference at rtol 1e-5, atol 1e-6; independent native PyTorch L2 absent', 'Public run_qwen3_emb via task-local test_demo_embedding_public.py::test_public_demo_embedding_text_entry_cuda; full machine command private', 'One selected CUDA test passed, zero failed or skipped, exit 0 and fallback 0; same-engine consistency only', 'L1/L4 bounded pass; independent L2 pending; L3 not applicable to inference-only function', 'The historical batch covers the substituted local checkpoint and same-engine consistency'),
    'quantize-bnb-reward-nf4': (
        'Original public Shanghai_AI_Laboratory/internlm2-1_8b-reward weights',
        'First 1000 public alpaca-gpt4-data-zh rows with max_batch_size 16; two fixed Chinese texts for independent numerical comparison',
        'BNB int4 NF4', 'Swift ff512877 / 4.5.2; Jittor adaptation commit 1b215ccc; independent native Torch/BitsAndBytes CUDA',
        'Independent native Torch scores on the same two texts: maximum absolute difference 0.000434 <= 0.08, relative L2 0.002523 <= 0.02, ranking unchanged',
        'Public swift export --quant_bits 4 --quant_method bnb followed by swift infer --val_dataset <public dataset>#1000 --max_batch_size 16; complete local public model, data and derived tokenizer paths replace remote IDs; full task-local command retained privately',
        'One-GPU CUDA persisted reload, numerical comparison and public infer with 1000 valid JSONL rows exited zero; fallback 0; two earlier failures retained',
        'Bounded L1/L2/L4 for the selected reward_model/bnb.sh recipe; L3 not applicable without training state',
        'Local tokenizer remaps seven reward special tokens to original reserved IDs without changing model weights; the shell file was not executed literally. At that batch the other 15 official scripts in the directory were unverified; whole row stays partial'),
    'quantize-bnb-qwen2-nf4': (
        'Qwen2-0.5B', 'Fixed five-token input; complete local model replaces the pointer-only original Qwen2.5-1.5B',
        'BNB 4-bit NF4 with double quantization',
        'Swift ff512877 / 4.5.2; isolated Jittor adaptation commit 1b215ccc; native Torch 2.11 with BNB 0.50.2, adapted BNB 0.43.3',
        'Independent native Torch/BitsAndBytes on CUDA: mean absolute error 0.061785 <= 0.10, relative L2 0.016716 <= 0.10, Top-10 overlap 10 >= 8',
        'Public swift export --quant_method bnb --quant_bits 4 --bnb_4bit_quant_type nf4 --bnb_4bit_use_double_quant true; caller supplies model and output directories; full task-local runner is not published',
        'Selected one-GPU CUDA export, persisted reload and numerical comparison passed; structure tests 1409 passed, 4 skipped; earlier failures retained',
        'Bounded L1/L2/L4; L3 does not apply to export-only workflow',
        'Original Qwen2.5-1.5B has a separate bounded batch below; AWQ/GPTQ/FP8, other models and performance remain unverified; native and adapted BNB/Triton versions differ; no whole-task pass claim'),
    'quantize-bnb-qwen25-nf4': (
        'Qwen2.5-1.5B-Instruct', 'The original bnb.sh model and one fixed five-token input; a complete local copy of the public weights',
        'BNB 4-bit NF4 with double quantization',
        'Swift ff512877 / 4.5.2; Jittor adaptation commit 1b215ccc; native Torch 2.11 with BNB 0.50.2, adapted BNB 0.43.3',
        'Independent native Torch/BitsAndBytes CUDA: mean absolute logit error 0.027776 <= 0.10, relative L2 0.011126 <= 0.10, Top-10 overlap 10 >= 8',
        'Public swift export with the original BNB flags; explicit --model_type qwen2 --template qwen2_5 disambiguate the local model path; complete task-local runner is not published',
        'The selected one-GPU CUDA export, persisted artifact reload and numerical comparison passed; earlier path and template preflight failures are retained',
        'Bounded L1/L2/L4 for the original bnb.sh Qwen2.5-1.5B recipe; L3 does not apply to export-only workflow',
        'The literal shell script was not executed unchanged; at that batch 17 other scripts in the linked directory were unverified; other models and performance remain unverified; no whole-task pass claim'),
    'quantize-gptqv2-qwen25': (
        'Qwen2.5-1.5B-Instruct', 'Original Chinese and English Alpaca CSV inputs, 500 rows each; 256 quantization samples and a fixed five-token inference input',
        'GPTQ v2 4-bit export; BF16 persisted reload',
        'Swift ff512877 / 4.5.2; isolated Jittor source commit 31181733; independent native Torch reference',
        'Independent native Torch CUDA on the same input: mean absolute logit error 0.016019 <= 0.10, relative L2 0.006035 <= 0.10, Top-10 overlap 10 >= 8',
        'Public swift export --quant_method gptq_v2 --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048; explicit --model_type qwen2 --template qwen2_5 for the verified local model copy; full task-local runner remains private',
        'Selected one-GPU CUDA native and adapted exports, persisted BF16 reloads, finite logits and numerical comparison passed; earlier failed attempts retained',
        'Bounded L1/L2/L4 for the original gptq_v2.sh model and data; L3 does not apply to export-only workflow',
        'Literal shell script was not run unchanged; a separate FP16 reload diagnostic failed under BF16 export and is not acceptance precision. Four official scripts now have bounded evidence; the other 14 and whole-row support remain unverified'),
    'quantize-gptq-qwen25': (
        'Complete local copy of the original public Qwen2.5-1.5B-Instruct model',
        'Original Chinese and English Alpaca calibration data, 500 rows each; 256 samples, batch 1, max_length 2048; same fixed five-token reload input',
        'GPTQ 4-bit export with persisted BF16 reload',
        'Fixed Swift ff512877 / 4.5.2; isolated Jittor source commit 31181733; independent native Torch CUDA',
        'Same-input independent native Torch CUDA: mean absolute logit error 0.015472 <= 0.10, relative L2 0.005839 <= 0.10, Top-10 overlap 10 >= 8',
        'Public swift export --quant_method gptq --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048; explicit --model_type qwen2 --template qwen2_5 for the verified local model copy; complete task-local runner retained privately',
        'Selected one-GPU CUDA native and adapted exports and persisted BF16 reloads exited 0; all 151936 logits on each side were finite and the numerical comparison passed',
        'Bounded L1/L2/legacy workflow L4 for the original gptq.sh recipe; export-only L3 does not apply; public performance unmeasured',
        'Literal shell script was not run unchanged; earlier post-export disk-quota failure and separate FP16 reload diagnostic failure are retained, while FP16 was not the acceptance precision. No whole-row pass'),
    'quantize-gptq-reward': (
        'Original public InternLM2-1.8B reward weights',
        'Original Chinese and English Alpaca calibration data, 1000 rows each, plus 1000 Chinese validation rows; same token IDs on two fixed Chinese reference inputs',
        'Reward-model GPTQ 4-bit; max_length 2048 and inference max_batch_size 16',
        'Fixed Swift ff512877 / 4.5.2; isolated Jittor source commit 31181733; independent native Torch CUDA',
        'Same-input independent native Torch CUDA: maximum absolute score error 0.000881 <= 0.08, relative L2 0.013053 <= 0.02, and matching ranking',
        'Public swift export --quant_method gptq --quant_bits 4 --max_length 2048 followed by swift infer --max_batch_size 16; verified local copies replace the original public data IDs; complete task-local runner retained privately',
        'Selected one-GPU CUDA native and adapted exports, persisted reloads and inference exited 0; 1000 valid Chinese-validation JSONL rows and the independent score comparison passed',
        'Bounded L1/L2/legacy workflow L4 for the original reward_model/gptq.sh recipe; no training state, so L3 does not apply; public performance unmeasured',
        'Original remote-ID shell was not run literally; seven tokenizer metadata IDs were corrected in the task-local view. Earlier reward BNB parser and out-of-range failures remain; other scripts and whole-row support are unverified'),
    'quantize-bert-bnb-nf4': (
        'Public Chinese BERT classifier and swift/test_bert LoRA adapter',
        'Two fixed Chinese classification texts with matched tokenizer, tokens, masks and labels',
        'BNB 4-bit NF4',
        'Swift ff512877 / 4.5.2; Jittor adaptation commit 1b215ccc; native Torch 2.11 with BNB 0.50.2, adapted BNB 0.43.3',
        'Independent native Torch/BitsAndBytes CUDA: maximum absolute logit error 0.004146 <= 0.08, relative L2 0.002840 <= 0.02, both labels equal',
        'Public swift export merged LoRA, exported with --quant_bits 4 --quant_method bnb, then swift infer; local path set seq_cls, dummy template and two labels; machine-specific runner retained privately',
        'Selected one-GPU CUDA merge, export, persisted reload, two-text inference and native numerical comparison exited 0; fallback 0',
        'Bounded L1/L2/L4 for this BERT BNB configuration; L3 not applicable without training state',
        'The shell script was not executed literally; only bert/bnb.sh is covered. At that batch 16 other scripts in the 18-script directory were unverified; no whole-row pass claim'),
}


def load_details(task_keys):
    data = json.loads((ROOT / 'support/public-task-details.json').read_text())
    if set(data) != {'schema_version', 'batches'} or data['schema_version'] != 1:
        raise ValueError('Invalid public task detail registry')
    seen = set()
    for row in data['batches']:
        if set(row) != {'task', 'id', 'device', 'source', *FIELDS}:
            raise ValueError('Non-whitelisted task detail field')
        if row['task'] not in task_keys or not (row['device'] == 'cuda' or
                (row['task'], row['id'], row['device']) ==
                ('examples/export/merge_lora.sh', 'merge-lora-simpo-cpu', 'cpu')):
            raise ValueError('Unknown task or device')
        if not re.fullmatch(r'[a-z0-9-]+', row['id']) or row['id'] in seen:
            raise ValueError('Invalid or duplicate batch ID')
        seen.add(row['id'])
        if row['id'] not in ENGLISH or len(ENGLISH[row['id']]) != len(FIELDS):
            raise ValueError('Missing English summary')
        old = ('https://github.com/JittorEcosystem/jittor-ms-swift/blob/'
               'c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#'
               + re.sub('[^a-z0-9]+', '-', row['task'].lower()).strip('-'))
        public_blob = re.fullmatch(
            r'https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/[0-9a-f]{40}',
            row['source'])
        local_evidence = (row['id'], row['source']) in {
            ('phi4-tuner-cuda', 'cuda-evidence/phi4-tuner-cuda13.md'),
            ('loss-scale-cuda', 'cuda-evidence/loss-scale-205134-205214.md'),
            ('qwen3-reasoning-parser-201895', 'cuda-evidence/qwen3-reasoning-parser-201895.json'),
            ('merge-lora-simpo-cuda', 'cuda-evidence/merge-lora-simpo-cuda.md'),
            ('sglang-demo-201406', 'cuda-evidence/sglang-demo-201406.md'),
            ('sglang-tp-201477', 'cuda-evidence/sglang-tp-201477.md'),
            ('transformers-bert-official-cuda', 'cuda-evidence/transformers-bert-official-local.md'),
            ('merge-lora-simpo-cpu', 'cuda-evidence/merge-lora-simpo-cpu.md'),
            ('grounding-animal-qwen25-vl', 'cuda-evidence/grounding-animal-qwen25-vl-local.md'),
            ('agent-deploy-214691', 'cuda-evidence/agent-deploy-214691.md'),
            ('bert-deploy-local', 'cuda-evidence/bert-deploy-local.md'),
            ('cpo-qwen2-four-step', 'cuda-evidence/cpo-qwen2-local.md'),
            ('simpo-qwen2-four-step', 'cuda-evidence/simpo-qwen2-local.md'),
            ('seq-cls-http-qwen2', 'cuda-evidence/seq-cls-http-qwen2-local.md'),
            ('seq-cls-official-qwen2', 'cuda-evidence/seq-cls-official-qwen2-local.md'),
            ('sampler-sample-qwen2', 'cuda-evidence/sampler-sample-qwen2-local.md'),
            ('sampler-distill-qwen2-local', 'cuda-evidence/sampler-distill-qwen2-local.md'),
            ('app-qwen2-loopback', 'cuda-evidence/app-qwen2-loopback-local.md'),
            ('reranker-qwen3-text', 'cuda-evidence/reranker-infer-qwen3-text-local.md'),
            ('reranker-qwen3-vl-visual', 'cuda-evidence/reranker-infer-qwen3-vl-local.md'),
            ('custom-qwen2-bounded', 'cuda-evidence/custom-qwen2-local.md'),
            ('agent-demo-qwen25-direct', 'cuda-evidence/agent-demo-qwen25-local.md'),
            ('qwen3-demo-embedding-vl', 'cuda-evidence/qwen3-demo-embedding-cuda.md'),
            ('qwen3-demo-embedding-text', 'cuda-evidence/qwen3-demo-embedding-cuda.md'),
            ('embedding-infer-qwen2-text', 'cuda-evidence/embedding-infer-qwen2-local.md'),
            ('quantize-bnb-qwen2-nf4', 'cuda-evidence/quantize-bnb-qwen2-local.md'),
            ('quantize-bnb-qwen25-nf4', 'cuda-evidence/quantize-bnb-qwen25-local.md'),
            ('quantize-gptqv2-qwen25', 'cuda-evidence/quantize-gptqv2-qwen25-local.md'),
            ('quantize-gptq-qwen25', 'cuda-evidence/quantize-gptq-qwen25-local.md'),
            ('quantize-gptq-reward', 'cuda-evidence/quantize-gptq-reward-local.md'),
            ('quantize-bert-bnb-nf4', 'cuda-evidence/quantize-bnb-bert-local.md'),
            ('quantize-bnb-reward-nf4', 'cuda-evidence/quantize-bnb-reward-local.md'),
            ('eval-url-gsm8k-qwen25-l2', 'cuda-evidence/eval-url-gsm8k-qwen25-l2-local.md'),
            ('eval-llm-gsm8k100-two-backends', 'cuda-evidence/eval-llm-gsm8k100-local.md'),
        } and (ROOT / 'docs' / row['source']).is_file()
        if row['source'] != old and not public_blob and not local_evidence:
            raise ValueError('Unexpected public provenance')
        for field in FIELDS:
            value = row[field]
            path_match = re.search(r'(?<!\w)/[A-Za-z_][\w.-]*/', value) if isinstance(value, str) else None
            if (not isinstance(value, str) or not value or
                    (path_match and path_match.group(0) != '/infer/') or
                    re.search(r'(?<!\d)\d{5,7}\.\d{1,4}(?!\d)', value) or
                    re.search(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])', value)):
                raise ValueError('Non-public task detail')
    if seen != set(ENGLISH):
        raise ValueError('Missing public task summary')
    return data['batches']


def field(row, key, english):
    return ENGLISH[row['id']][FIELDS.index(key)] if english else row[key]
