# CUDA-06 mixed-objective DPO one-step evidence

RTX 4090 job 157611 completed with exit 0:0. JUnit reports one passing test, `tests/test_mpo_public_integration.py::test_mpo_12k_trace_and_public_training_step`. Its public DPO path used sigmoid, bco_pair and sft losses with weights 0.8, 0.2 and 1.0. It reached step 1 with loss 2.287981 and gradient norm 177.380066. CUDA fallback count remained zero. The test reused existing scalar trace inputs.

Integration `fc5bc2c2d4a07267b0a91e5c3272dbca7388e2fe`, Jittor and compat `507742d6c03fcad9a8609d078811dc5c4f7eea00`, ms-swift 4.5.2 archive `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. This record covers the single mixed-objective step. Pure sigmoid DPO and training convergence are outside its scope.

Original SHA256 values: stdout `f9d2c8786d541b92ea9dc09ddaaaa55f6f49fca2c52706d812abfe11ccb06789`, stderr `5aa3ee97cf3d93f7bcc06017708e890a39a1b56259bf0926d6958da368a85b2e`.
