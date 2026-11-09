import argparse
from contextlib import redirect_stdout
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda : stream.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()

def package_files(package):
    return {path.relative_to(package).as_posix(): digest(path) for path in sorted(package.rglob('*')) if path.is_file() and '__pycache__' not in path.parts and (path.suffix not in ('.pyc', '.pyo'))}

class SnapshotObserver:
    """Inspect actual tensors at the maintained probe's serialization boundary."""

    def __init__(self, runtime, device, script, *, allow_scalar_counter=False, verify_cuda_pointer=False):
        (self.runtime, self.device, self.script) = (runtime, device, str(script))
        self.allow_scalar_counter = allow_scalar_counter
        self.verify_cuda_pointer = verify_cuda_pointer
        self.records = []

    def __call__(self, frame, event, _argument):
        if event != 'call' or frame.f_code.co_filename != self.script or frame.f_code.co_name not in ('snapshot', '_numpy_snapshot'):
            return
        value = frame.f_locals['value']
        if value.device.type != self.device:
            raise AssertionError('Actual VERL tensor device mismatch before serialization')
        dtype = str(value.dtype)
        if dtype not in ('float32', 'torch.float32'):
            if not (self.allow_scalar_counter and dtype in ('int64', 'torch.int64') and (tuple(value.shape) == ())):
                raise AssertionError('Actual VERL tensor is not FP32 before serialization')
        row = {'device': value.device.type, 'dtype': dtype, 'shape': list(value.shape)}
        if self.runtime == 'jittor':
            value.sync()
            row.update(location=value.location(), dispatch=sys.modules['jittor'].core.dispatch_context([value])[0])
            if row['location'] != ('cpu' if self.device == 'cpu' else 'device') or row['dispatch'] != ('acl' if self.device == 'npu' else self.device):
                raise AssertionError('Physical VERL tensor residency/dispatch mismatch before serialization')
        if self.verify_cuda_pointer and self.device == 'cuda':
            import ctypes
            ordinal = ctypes.c_int(-1)
            status = ctypes.CDLL('libcuda.so.1').cuPointerGetAttribute(ctypes.byref(ordinal), 9, ctypes.c_void_p(value.data_ptr()))
            if status != 0 or ordinal.value != value.device.index:
                raise AssertionError('Actual CUDA pointer belongs to another device')
            row['pointer_device'] = ordinal.value
        self.records.append(row)

def installed_distribution(source, module):
    package = Path(module.__file__).resolve().parent
    import_name = {'ms-swift': 'swift'}.get(source['repo'], source['repo'])
    expected = {row['path']: row['sha256'] for row in source['package_sources']}
    actual = {}
    for (name, wanted) in expected.items():
        relative = Path(name)
        if relative.parts[0] == 'src':
            relative = Path(*relative.parts[1:])
        if relative.parts[0] != import_name:
            raise ValueError('Unexpected upstream package path: ' + name)
        path = package.joinpath(*relative.parts[1:])
        if not path.is_file() or digest(path) != wanted:
            raise ValueError('Installed source differs from clean upstream: ' + name)
        actual[name] = digest(path)
    version = str(module.__version__)
    if version != source['upstream']['version']:
        raise ValueError('Installed release version differs from upstream')
    files = package_files(package)
    result = {'repo': source['repo'], 'version': version, 'source_sha256': actual, 'installed_files_sha256': files, 'package': str(package)}
    return result
