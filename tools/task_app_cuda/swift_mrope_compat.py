"""Support mRoPE position writes into the Jittor vLLM buffer view."""


def patch_mrope(module):
    import numpy as np

    embedding = module.MRotaryEmbedding
    original = embedding.get_next_input_positions_tensor

    def write_positions(out, out_offset, mrope_position_delta, context_len, num_new_tokens):
        if str(out.dtype) != "torch.int64":
            return original(out, out_offset, mrope_position_delta, context_len, num_new_tokens)
        start = mrope_position_delta + context_len
        values = np.arange(start, start + num_new_tokens, dtype=np.int64)
        out[:, out_offset:out_offset + num_new_tokens] = values

    embedding.get_next_input_positions_tensor = staticmethod(write_positions)


def register(register_module_patch):
    register_module_patch("vllm.model_executor.layers.rotary_embedding.mrope", patch_mrope)
