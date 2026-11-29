import faulthandler

from vllm_cpu_worker_v3 import CpuControlWorker


class TracedWorker(CpuControlWorker):
    def init_device(self):
        faulthandler.dump_traceback_later(90, repeat=True)
        return super().init_device()
