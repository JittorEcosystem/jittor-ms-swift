import importlib
from unittest.mock import patch

from vllm_cpu_worker_cache import CacheBudgetWorker


class QwenCacheBudgetWorker(CacheBudgetWorker):
    def compile_or_warm_up_model(self):
        model_type = self.model_config.hf_config.model_type
        if model_type != "qwen2_5_vl":
            return super().compile_or_warm_up_model()

        warmup = importlib.import_module("vllm.model_executor.warmup.kernel_warmup")
        kimi = importlib.import_module("vllm.model_executor.warmup.kimi_k3_triton_warmup")

        def skip_kimi(worker):
            assert worker.model_config.hf_config.model_type == "qwen2_5_vl"
            print("VLLM_KIMI_WARMUP_NOT_APPLICABLE model=qwen2_5_vl", flush=True)

        with patch.object(kimi, "kimi_k3_triton_warmup", skip_kimi):
            if hasattr(warmup, "kimi_k3_triton_warmup"):
                with patch.object(warmup, "kimi_k3_triton_warmup", skip_kimi):
                    return super().compile_or_warm_up_model()
            return super().compile_or_warm_up_model()
