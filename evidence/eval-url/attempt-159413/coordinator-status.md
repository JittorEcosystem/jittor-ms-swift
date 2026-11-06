# CUDA online service evaluation

Job 159413 completed with exit 0:0 on one RTX 4090. The local adaptation `test_eval_url_local.py::test_native_service_eval_local` reported 1 passed, 0 failed and 0 skipped. Its reference is Swift `tests/eval/test_eval.py::test_eval_url` at `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`.

EvalScope Native 1.14.1 sent two offline GSM8K main/test samples to a loopback Swift HTTP service using Qwen2-0.5B. Both responses returned HTTP 200 and exactly 32 generated tokens. The two prediction rows matched the service prompt hashes. The report recorded two samples and accuracy 0.0. All 290 parameter tensors were on cuda:0, with fallback 0 before and after. This covers the local Native configuration. ARC, Qwen2-VL-7B, other evaluation backends, and external endpoints are outside the tested scope.

Runtime identity: downstream checkout `95a595397692edd9eae5794c869aa6be088f4f15`, Jittor source `507742d6c03fcad9a8609d078811dc5c4f7eea00`, loaded core SHA256 `07e7cbf7c41db4da41b537fc34c2ebc587f70cc4da55e382f74e9bd46790357c`, compat wheel SHA256 `02707223977024343e76fb90cf5282456965e46537b4bb94bbac058405e613c3`, and installed integration wheel SHA256 `3fc9870298cee457946a49410ed537e1584521bd4fe2444d526f449ad0c76e51`.

Original SHA256 values: stdout `2ca48ab7746c71b538e9133e22cd9de51ffc7055b4184fc504867883ab5d73ad`, stderr `7238dd48d9796aad62815339db8aba117ecf98012b998fe6b50af5fb2573716d`, JUnit `ad95e054bfccc06d4ce5bb99cfb3199c42fb1d1d665ac354eac955fe38891c60`. Earlier failures, including job 159384 (wrapper timeout, exit 124:0), are retained separately in the task archive.
