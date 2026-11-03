# CUDA-24: public early-stop training

Public ms-swift4.5.2 SFT with Qwen2.5-1.5B-Instruct, a BF16 model and FP32 LoRA stopped through the real EarlyStopCallback at step3 of12, with three evaluation records and logging_steps=1. The grad-norm compatibility regression passed (1 passed,6 deselected).

Tested downstream588465d3fab166839042f7ca5d5a10d6b64b1bab; Swift ff5128777dd3dc5538f1a95fbcc29442c327d7d2; installed core fa124604ffbca11ec2236b647d0725621d5b1298 and compat f82913e38fbf0487e64a898449a75e1021e520c4. The core fix is published on the personal fork cuda branch; the global77236a recipe is unchanged.

Job153182 on RTX4090/CUDA12.2.140/Python3.11 ended FAILED1:0 after8:39. Training completed; the final verifier searched one directory too shallow. Recursive discovery of trainer/v0-*/checkpoint-*/trainer_state.json passed on retained outputs without retraining. FAILED is not relabeled COMPLETED.

Of196 LoRA-B tensors,193 became nonzero, with maximum absolute value0.0009999998146668077. Zero initialization follows effective init_weights=True and pinned PEFT source, without an independently captured pre-step snapshot. Evaluation losses were0.20808531/0.20510913/0.20510913; the public callback reported stable metrics at step3.

All1176 core,192 compat and8 downstream hashed RECORD entries verified. Eight legacy jittor_torch entries mismatch because compat overwrote overlapping paths; this limitation is retained and no whole-environment integrity pass is claimed.

[Reusable scripts](../../tools/task_early_stop/) and [bounded configuration with external evidence hashes](../accepted-configurations.json). Raw logs, per-file records and weights remain external. This does not establish numerical parity, performance, multi-GPU, resume or full-library support.
