"""Install a narrow patch when vLLM first imports its IPC reducer."""

import importlib.machinery
import inspect
import os
import sys

TARGET = "vllm.distributed.device_communicators.shm_broadcast"


class LayoutPatchFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None:
            return None
        original = spec.loader.exec_module

        def load(module):
            original(module)
            source = inspect.getsource(module._reduce_tensor)
            needle = "        and tensor.layout == torch.strided"
            assert source.count(needle) == 1
            replacement = """        and (
            getattr(tensor, "layout", None) == torch.strided
            or (
                getattr(tensor, "layout", None) is None
                and isinstance(tensor, __import__("jittor").Var)
            )
        )"""
            exec(compile(source.replace(needle, replacement), __file__, "exec"), vars(module))
            print(f"VLLM_IPC_PATCH_ACTIVE pid={os.getpid()}", flush=True)

        spec.loader.exec_module = load
        return spec


sys.meta_path.insert(0, LayoutPatchFinder())

# Registry inspection is an independent metadata subprocess, not a rank.
if "vllm.model_executor.models.registry" in sys.orig_argv:
    for name in tuple(os.environ):
        if name.startswith("JT_NCCL_") or name in {
            "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
            "MASTER_ADDR", "MASTER_PORT", "JITTOR_TORCH_DISTRIBUTED_STORE_FILE",
        }:
            os.environ.pop(name)
    os.environ["JT_BUILD_USE_NCCL"] = "0"
    os.environ["JITTOR_TORCH_DISTRIBUTED_AUTO_INIT"] = "0"

class FlashCacheExportFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "flash_attn":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None:
            return None
        original = spec.loader.exec_module

        def load(module):
            original(module)
            if not hasattr(module, "flash_attn_with_kvcache"):
                def flash_attn_with_kvcache(*args, **kwargs):
                    from jittor_vllm.flash_attn import flash_attn_with_kvcache as implementation
                    return implementation(*args, **kwargs)
                module.flash_attn_with_kvcache = flash_attn_with_kvcache

        spec.loader.exec_module = load
        return spec


sys.meta_path.insert(0, FlashCacheExportFinder())
