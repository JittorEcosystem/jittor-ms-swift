import torch
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from vllm_cpu_worker_slots_v3 import EagerSlotMappingWorker


class ParallelEmbeddingWorker(EagerSlotMappingWorker):
    def load_model(self, *, load_dummy_weights=False):
        result = super().load_model(load_dummy_weights=load_dummy_weights)
        if not hasattr(torch.ops._C, "vocab_parallel_embedding"):
            switched = 0
            for module in self.model_runner.model.modules():
                if isinstance(module, VocabParallelEmbedding) and module.use_fused_embedding:
                    module.use_fused_embedding = False
                    switched += 1
            print(f"VLLM_PARALLEL_EMBEDDING_COMPOSITE layers={switched}", flush=True)
        return result
