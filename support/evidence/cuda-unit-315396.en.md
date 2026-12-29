# GLM-4V-9B

`tests/test_align/test_vllm_vlm.py::test_glm4v`

315125.0 (cscg-qh04, 14918 MiB) · 315396.0 (cscg-qh04, 14020 MiB)

Both runs used BF16, a 4096-token limit, 0.6 GPU memory utilization and a 16 GiB weight offload setting. The candidate used LBHNC, 512 KV blocks of 16 slots and synchronization at initial allocation and mapping. Both produced nonempty responses with 1612 prompt tokens and 64 generated tokens. Preprocessed pixels and wording differed. The candidate logged forced EngineCore cleanup after pytest passed. The illegal access with the default block count remains unresolved.

Native and candidate steps each completed the upstream test, which prints the response without a text assertion on one RTX 4090. Memory figures above are sampled peaks. The candidate parent reported zero fallbacks at exit. Worker checks cover startup only. Token scores were not collected. This functional result grants neither L2 nor pinned acceptance.

[JSON](cuda-unit-315396.json) · [903f08c](https://github.com/JittorEcosystem/jittor-ms-swift/commit/903f08ca830e66df6522b9a3920bac345c09bbd7)
