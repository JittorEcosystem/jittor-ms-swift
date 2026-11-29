import torch.distributed as dist

from vllm_cpu_worker_mrope_v3 import MropePositionWorker


class SubgroupWorker(MropePositionWorker):
    def init_device(self):
        original = dist.all_gather_into_tensor

        def gather(output_tensor, input_tensor, group=None, async_op=False):
            if group is None or dist.get_world_size(group) in (1, dist.get_world_size()):
                return original(output_tensor, input_tensor, group=group, async_op=async_op)
            if async_op or dist.get_backend(group) != "nccl":
                return original(output_tensor, input_tensor, group=group, async_op=async_op)
            expected = input_tensor.numel() * dist.get_world_size(group)
            if output_tensor.numel() != expected:
                raise ValueError("NCCL subgroup gather output size mismatch")
            result = group.all_gather(input_tensor.reshape(-1))
            output_tensor.copy_(result.reshape(output_tensor.shape))

        dist.all_gather_into_tensor = gather
        return super().init_device()
