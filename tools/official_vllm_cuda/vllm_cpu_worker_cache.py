import jittor as jt
import torch

from vllm_cpu_worker_trace import TracedWorker


class CacheBudgetWorker(TracedWorker):
    def determine_available_memory(self):
        before, _ = torch.cuda.mem_get_info(self.device)
        proposed = super().determine_available_memory()
        jt.clean()
        free, total = torch.cuda.mem_get_info(self.device)
        print(f"VLLM_KV_PREFLIGHT device={self.device} before={before} "
              f"free={free} total={total} budget={proposed}", flush=True)
        assert 0 < proposed and free >= proposed + 2 * 1024**3
        return proposed
