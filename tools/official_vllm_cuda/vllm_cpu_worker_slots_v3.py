import torch
from vllm.v1.kv_cache_interface import EncoderOnlyAttentionSpec

from vllm_cpu_worker_qwen import QwenCacheBudgetWorker


def eager_slot_mappings(runner, num_tokens_padded, num_reqs_padded,
                        num_tokens_unpadded, ubatch_slices=None):
    config = getattr(runner, "kv_cache_config", None)
    groups = config.kv_cache_groups if config is not None else ()
    if not groups:
        return None, None
    assert num_reqs_padded is not None
    assert 0 <= num_tokens_unpadded <= num_tokens_padded
    by_group = {}
    by_layer = {}
    for gid, group in enumerate(groups):
        if isinstance(group.kv_cache_spec, EncoderOnlyAttentionSpec):
            valid = torch.zeros((num_tokens_unpadded,), dtype=torch.int64, device=runner.device)
        else:
            valid = runner.input_batch.block_table[gid].slot_mapping.gpu[:num_tokens_unpadded]
        padding = num_tokens_padded - num_tokens_unpadded
        if padding:
            tail = torch.full((padding,), -1, dtype=valid.dtype, device=valid.device)
            valid = torch.cat((valid, tail)) if num_tokens_unpadded else tail
        by_group[gid] = valid
        by_layer.update((name, valid) for name in group.layer_names)
    if ubatch_slices is not None:
        by_layer = [{name: mapping[batch.token_slice] for name, mapping in by_layer.items()}
                    for batch in ubatch_slices]
    return by_group, by_layer


class EagerSlotMappingWorker(QwenCacheBudgetWorker):
    def init_device(self):
        result = super().init_device()
        runner = self.model_runner
        assert self.model_config.enforce_eager
        runner._get_slot_mappings = eager_slot_mappings.__get__(runner)
        return result
