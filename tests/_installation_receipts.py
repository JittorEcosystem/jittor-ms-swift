"""Complete host-only launcher fixtures from real temporary metadata files.

These are not framework installations, imports, tensor observations or device
evidence. No package is installed in the interpreter running the host tests.
"""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import runtime_context
import asset_access
import os
import sys


def host_installation_receipt(tmp_path, *, backend='torch', device='cpu'):
    config = json.loads((Path(__file__).resolve().parents[1]/'compatibility.json').read_bytes())
    versions = dict(config['recipe_versions'])
    versions.update({'torch':'2.7.1', 'torch-npu':'2.7.1', 'jittor':config['framework_version'],
                     'jittor-compat':config['compat_version'], config['package']:config['version']})
    root = Path(tempfile.mkdtemp(prefix='host-installation-fixture-', dir=tmp_path))
    for name, version in versions.items():
        directory = root/(name.replace('-','_')+'-'+version+'.dist-info')
        directory.mkdir()
        (directory/'METADATA').write_bytes(f'Name: {name}\nVersion: {version}\n'.encode())
        (directory/'RECORD').write_bytes(b'host-only-metadata-fixture\n')
        (directory/'INSTALLER').write_bytes(b'host-contract-fixture\n')

    required = ('torch',) + (('torch-npu',) if device == 'ascend' else ()) if backend == 'torch' else (
        'jittor', 'jittor-compat', config['package'])
    record = dict(backend=backend, device=device, host_contract_fixture=True, device_execution=False,
                  numerical_support=False, node_placement={}, recipe_versions=dict(config['recipe_versions']))
    with patch.object(sys, 'path', [str(root), *sys.path]):
        with runtime_context._installation_guard(config, record, required):
            pass
    assert runtime_context.installation_receipt_valid(record)
    policy = asset_access.policy(environ=dict(os.environ, **asset_access.offline_environment(False)))
    record.update(asset_access_policy_before=policy,asset_access_policy_after=policy)
    return record
