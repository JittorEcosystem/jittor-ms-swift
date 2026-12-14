# Original Qwen2-7B PT logprobs L1

The pinned MS-Swift 4.5.2 `ff512877` node `tests/deploy/test_logprobs.py::test_pt` passed at candidate Step `263404.0` on qh04 / one RTX 4090: JUnit 1 passed, no failures/skips, parent fallback count zero. [Receipt](b-qwen2-7b-logprobs-original-l1-20261214.json); the original JUnit is SHA256-verified and retained outside the repository.

The original `Qwen/Qwen2-7B-Instruct` revision `39693e977abe9d530648468641ad032a02ba93f7` retains its private configuration; all four shards, official SHA256s, index and safetensors headers were verified. Original test source SHA256 `83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93` and its function, inputs and assertions are unchanged. Both nonstreaming and streaming `123*234=?` requests returned HTTP200; the original server recorded two samples,54 prompt tokens and42 generated tokens, with requested logprobs. Seed42,max_tokens256,temperature0.8,top_logprobs5 are unchanged; streaming retains top_k20/top_p0.8. Process ancestry confirms the listener is the original deploy child.

Candidate tree `a9a198b57c6fcdbe209cab7eb09eb49950c89a52` and actual core SHA256 `d5cbeeb86d51ed359501e2eefd6b598291c703e8860ffde6762293968c0497af` use Transformers5.13.0 / candidate Torch2.0.2. Parent and deploy child each passed strict FA2 ABI checks against the actual GPU core with separate immutable loader receipts. This bounded integration tree does not certify default installation or publish its core snapshot.

Step297s / pytest271.936s; six CPUs and96GiB hostRAM. The host cgroup peaked at46,094,168,064B; roughly2second GPU samples observed15,483MiB, not an allocator peak or L4 claim. Monitor Step263404.1 shares the same allocated GPU; the whole Job still uses one GPU.

Retain263362.0's32GiB host OOM and263390.0's parent/child receipt collision. Only resource budget and private receipt ownership were repaired; no model,math,input or original assertion changed. This original node adds no arithmetic-answer or strengthened per-token logprob-completeness assertion. Exact7B Native full numerical comparison andL2 remain missing; noL3/L4 or whole-node acceptance is added. Candidate CUDA L1 increases by one only.

The deploy child captured the `error` fallback policy and both original requests succeeded. Its final counter was not separately sampled; the parent count is not presented as a measured child count.
