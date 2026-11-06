# CUDA Swift App loopback validation

Slurm job 159466 completed with exit 0:0 in 43 seconds. The local adaptation `test_swift_app_local.py::test_swift_app_loopback_chat` reported 1 passed in 38.45 seconds. It exercised the public `swift app` base URL entry at Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` with `--task_type causal_lm` and streaming enabled.

Gradio Client submitted one fixed prompt to the loopback application. The Qwen2-0.5B model service returned a nonempty streaming HTTP 200 reply with the matching prompt hash. All 290 parameter tensors were on cuda:0 and the fallback counter stayed at 0. This validates the local Transformers configuration and one interaction. The original vLLM configuration remains outside this scope. The non-streaming failure from job 159462 is retained separately.

Core source `507742d6c03fcad9a8609d078811dc5c4f7eea00`, compat wheel SHA256 `02707223977024343e76fb90cf5282456965e46537b4bb94bbac058405e613c3`, integration wheel SHA256 `3fc9870298cee457946a49410ed537e1584521bd4fe2444d526f449ad0c76e51`, downstream checkout `95a595397692edd9eae5794c869aa6be088f4f15`.

Archived SHA256 values: Slurm stdout `88479f5ef3cbd85f749c1f0d39f7dc5318b0b7c5212f0c11c880f239483f6ce9`, JUnit `a4e3e5aa3b2bd806e907da792392b5c2b9686c1a6713e57aec671af3b625a751`, server receipt `c50c31edb18294f8191abf497fef69e2883fafee8478aa63a2dc3d5b1dcba7d0`.
