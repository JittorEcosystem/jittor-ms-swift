import jittor as jt
import numpy as np
import torch
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

from vllm_cpu_worker_embedding import ParallelEmbeddingWorker

_original = MRotaryEmbedding.get_next_input_positions_tensor


def _next_positions(out, out_offset, mrope_position_delta, context_len, num_new_tokens):
    if out.dtype != torch.int64:
        return _original(out, out_offset, mrope_position_delta, context_len, num_new_tokens)

    start = mrope_position_delta + context_len
    values = np.arange(start, start + num_new_tokens, dtype=np.int64)
    out[:, out_offset:out_offset + num_new_tokens] = values


class MropePositionWorker(ParallelEmbeddingWorker):
    def init_device(self):
        jt.flags.auto_graph_replay = 0
        print("VLLM_JITTOR_AUTO_GRAPH_REPLAY=0", flush=True)
        MRotaryEmbedding.get_next_input_positions_tensor = staticmethod(_next_positions)
        MRotaryEmbedding.forward_cuda = MRotaryEmbedding.forward_native
        return super().init_device()
