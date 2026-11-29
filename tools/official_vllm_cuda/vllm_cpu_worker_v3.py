from vllm.v1.worker.gpu_worker import Worker
from vllm_cpu_control_v3 import install


class CpuControlWorker(Worker):
    def init_device(self):
        install()
        return super().init_device()
