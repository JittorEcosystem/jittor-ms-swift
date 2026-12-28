"""Expose the driver-reported opt-in limit on the candidate device properties."""
import ctypes
from functools import lru_cache

@lru_cache(maxsize=None)
def optin(index):
    if index != 0:
        raise ValueError('single visible GPU only')
    driver = ctypes.CDLL('libcuda.so.1')
    device = ctypes.c_int()
    result = ctypes.c_int()
    for call, args in (
        (driver.cuInit, (0,)),
        (driver.cuDeviceGet, (ctypes.byref(device), index)),
        (driver.cuDeviceGetAttribute, (ctypes.byref(result), 97, device)),
    ):
        rc = call(*args)
        if rc:
            raise RuntimeError(f'{call.__name__} returned CUresult {rc}')
    if result.value <= 0:
        raise ValueError(result.value)
    return result.value


def attach(cls):
    if not hasattr(cls, 'shared_memory_per_block_optin'):
        cls.shared_memory_per_block_optin = property(lambda self: optin(self.index))


def install():
    import torch
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert type(props).__name__ == '_DeviceProps' and props.index == 0
    attach(type(props))
    actual = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    assert actual == optin(0) and actual >= props.shared_memory_per_block
    print('CUDA shared_memory_per_block_optin', actual, flush=True)
