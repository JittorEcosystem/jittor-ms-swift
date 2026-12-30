# Qwen-7B-Chat · CUDA L1

`tests/train/test_sft.py::test_llm_transformers_4_33` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3`

`Qwen/Qwen-7B-Chat` · `963988d198f3c3fb622a0a0119056873b8ded3bb`

`AI-ModelScope/alpaca-gpt4-data-zh#100` · `30822d2`
`AI-ModelScope/alpaca-gpt4-data-en#100` · `98c70d6`

The official name includes 4_33. Both environments used Transformers 4.56.2. This result makes no claim about version 4.33. Each run verified 31 model files, used one RTX 4090 on cscg-qh06 and passed one unchanged official test with no skips, failures or errors.

| Step | GPU | Runtime | JUnit (s) | JUnit SHA256 | Adapter SHA256 at step 25 |
|---|---|---|---:|---|---|
| 276880.0 | 4 | PyTorch 2.11.0+cu130 | 49.522 | `6144a3bd245a24b86709cf7d7fdbb4bf0896202aebb5a332cc4c708864ca7f65` | `400f10a0ea0a6a3e2aa04fb03c47dc2e485c099c2b0de86bbf79dab96f158655` |
| 276986.0 | 3 | [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/cab698c1bf8848bbc62ac1bcbfa956b9ca1be769) | 1205.317 | `f58f13f9a7f1b231abd07294109e458533f53da3a10ddcd1f28edf83fb7458e6` | `b7e09985a0f55a5a055910bb0fe1e421fba38e0b9d8266ec5a86951f96225e84` |

Device cgroups restricted each process to its allocation, including after the test set GPU visibility. The candidate passed a separate buffer migration regression before running the original 25-step training case. The runner collected only this node. Setup, call and teardown passed with zero backend fallbacks and matching hashes for 532 Swift source files. Step 276986.1 archived step 5 without a GPU. The final adapter hash comes from the job output manifest. The candidate used threaded data prefetch. The model code emitted deprecation warnings. First-step gradient norms were 0.57757032 and 0.58673936. The final adapter hashes differ. This records execution only.

`raw.log` SHA256 `6a07dcd202426cceedab79e1a0a339c715c0690c2f1a1fcad9a284b5da37e8ff`
