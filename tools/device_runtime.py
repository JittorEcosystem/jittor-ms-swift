"""Real-device checks shared by official execution and training evidence.

Ascend is the platform label, npu is Torch's tensor device, and acl is the
Jittor build/dispatch backend. These are checked independently.
"""
import hashlib
import importlib.machinery
import json
import os
from pathlib import Path
import platform
import re
import subprocess

DEVICES = ('cpu', 'cuda', 'ascend')


def platform_device(device):
    value = 'ascend' if device == 'npu' else device
    if value not in DEVICES:
        raise ValueError('Unsupported execution platform: ' + str(device))
    return value


def tensor_device(device):
    value = platform_device(device)
    return 'npu' if value == 'ascend' else value


def dispatch_backend(device):
    value = platform_device(device)
    return 'acl' if value == 'ascend' else value


def verify_tensor(value, device, jt=None, *, synchronize=True):
    """Verify the observed tensor, including native ACL residency for Jittor."""
    expected = tensor_device(device)
    actual = str(value.device).split(':')[0]
    if actual != expected:
        raise RuntimeError('Observed tensor device differs: expected %s, got %s' % (expected, value.device))
    record = {'device': str(value.device), 'device_type': actual}
    if jt is not None:
        if not isinstance(value, jt.Var):
            raise RuntimeError('Candidate observed tensor is not a Jittor Var')
        if synchronize:
            value.sync()
        physical = value.location()
        context = jt.core.dispatch_context([value])
        backend = context.backend if hasattr(context, 'backend') else context[0]
        if physical != ('cpu' if expected == 'cpu' else 'device') or backend != dispatch_backend(device):
            raise RuntimeError('Observed tensor physical residency or native dispatch differs')
        record.update(location=physical, dispatch_backend=backend, is_jittor_var=True)
    return record


def native_extension(path):
    path = Path(path).resolve()
    if not path.is_file() or not any(str(path).endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES):
        raise RuntimeError('Independent oracle requires a genuine native extension: ' + str(path))
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def ascend_hardware(torch, jt=None):
    """Bind the current logical device to an explicitly allocated physical board.

    The Jittor facade deliberately refuses get_device_name; npu-smi supplies
    real board identity for both sides, without synthesizing that public API.
    """
    raw_ids = os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '')
    if not re.fullmatch(r'\d+(,\d+)*', raw_ids):
        raise RuntimeError('Ascend execution requires explicit allocated ASCEND_RT_VISIBLE_DEVICES')
    physical_ids = [int(value) for value in raw_ids.split(',')]
    if len(set(physical_ids)) != len(physical_ids):
        raise RuntimeError('Allocated physical NPU IDs must be unique')
    logical = int(torch.npu.current_device())
    if logical < 0 or logical >= len(physical_ids):
        raise RuntimeError('Logical NPU index is outside the recorded physical allocation')
    physical = physical_ids[logical]
    command = ['npu-smi', 'info', '-t', 'board', '-i', str(physical)]
    raw = subprocess.check_output(command, text=True, timeout=30)
    board = {}
    for line in raw.splitlines():
        if ':' in line:
            key, value = line.split(':', 1)
            board[key.strip()] = value.strip()
    if not board.get('Serial Number') or not board.get('PCIe Bus Info'):
        raise RuntimeError('npu-smi did not provide a verifiable board serial and PCIe identity')
    hardware = '%s / %s / serial=%s / PCIe=%s / physical=%d' % (
        platform.node(), board.get('Product Name', 'Ascend'), board['Serial Number'], board['PCIe Bus Info'], physical)
    evidence = dict(hardware=hardware, hostname=platform.node(), machine=platform.machine(),
                    logical_device=logical, physical_device=physical, visible_physical_devices=physical_ids,
                    device_count=int(torch.npu.device_count()),
                    board=board, board_command=command, board_output_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                    allocation={name:os.environ.get(name) for name in ('SLURM_JOB_ID', 'SLURM_STEP_ID',
                        'SLURM_JOB_GPUS', 'SLURM_STEP_GPUS', 'ASCEND_RT_VISIBLE_DEVICES')})
    if jt is not None:
        capability = jt.capability.accelerator('acl')
        if capability.evidence.get('build_backend') != 'acl' or not getattr(jt.compiler, 'has_acl', False):
            raise RuntimeError('Ascend candidate was not built with the native ACL backend')
        evidence['build_backend'] = 'acl'
        evidence['capability_evidence'] = dict(capability.evidence)
    else:
        import torch_npu
        if getattr(torch_npu, '__jittor_acl_facade__', False):
            raise RuntimeError('Independent oracle loaded a Jittor torch_npu facade')
        evidence['torch_npu_version'] = torch_npu.__version__
        evidence['torch_npu_binary'] = native_extension(torch_npu._C.__file__)
    return evidence
