# LISA representative validation

Qwen2-0.5B FP32、seed42三步公开LISA：每步激活2层并切换，非激活层不变、fallback0。2361字段按用户批准参数门槛0.02复核0失败，旧0.005门槛5失败保留。

用户批准比较协议调整后，对已有结果事后复核；不是实现修复或重新训练。原Slurm FAILED与旧门槛失败保留。仅seed42三步，不声称3seed、其他模型/精度/恢复/多卡/性能或当前全局507742d pin通过。

Protocol change: userMessage01a1a473-112b-7313-87c3-c3de734f2d9d; commit after repository checks: userMessage01a1a475-561c-7a92-94a5-8f504ee8d7ac.

[Exact configuration and artifact hashes](../support/accepted-configurations.json). Source probes and historical reproduction scripts: tools/task_lisa/. Raw arrays/logs remain outside this repository.
