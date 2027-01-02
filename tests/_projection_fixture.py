"""Real temporary copies/RECORDs and host-only activation protocol objects.

These fixture modules implement no framework or tensor computation and grant
no Core/source/device acceptance. Every payload is owned by a real temp RECORD.
"""

import base64
import csv
import hashlib
from importlib.metadata import PathDistribution
import io
import os
from pathlib import Path
import shutil
import sys
from types import ModuleType, SimpleNamespace

import runtime_context
from _framework_receipts import framework_receipts, metadata
from protocol_runtime import _distribution_identity


def projection_fixture(tmp_path, monkeypatch):
    site = tmp_path / 'installed'
    pin = 'a' * 40
    identities = framework_receipts(site, pin)
    real = metadata(site)
    root = site / 'jittor/compat'
    payload = {
        'shim/runtime.py': b'def activation_status(owner):\n    return _status\n',
        'torch/context.py': b'class InstallContext:\n    pass\nclass ModuleRegistry:\n    pass\n',
        'shim/deploy.py': b'# Host-owned deployment protocol source\n',
        'shim/preflight.py': b'# Host-owned preflight protocol source\n',
        'shim/build.py': b'# Host-owned build protocol source\n',
        'shim/resources/torch/__init__.py': b'# Host fixture entry; never imported\n',
        'shim/resources/torch_dist_info/METADATA': b'Metadata-Version: 2.1\nName: torch\nVersion: 2.11.0\nSummary: Host projection fixture\n',
        'shim/resources/torch_dist_info/top_level.txt': b'torch\n',
    }
    owner = Path(identities['jittor-compat']['metadata_directory'])
    rows = list(csv.reader(io.StringIO((owner / 'RECORD').read_text())))
    for name, value in payload.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        hashed = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b'=').decode()
        rows.append(['jittor/compat/' + name, 'sha256=' + hashed, str(len(value))])
    stream = io.StringIO()
    csv.writer(stream).writerows(rows)
    (owner / 'RECORD').write_text(stream.getvalue(), encoding='utf-8', newline='')
    identities['jittor-compat'] = _distribution_identity(
        'jittor-compat', root / '__init__.py', pin, dist=PathDistribution(owner)
    )
    modules = {}
    for name, relative in [
        ('jittor.compat.shim.runtime', 'shim/runtime.py'),
        ('jittor.compat.torch.context', 'torch/context.py'),
    ]:
        module = ModuleType(name)
        module.__file__ = str(root / relative)
        exec(compile(payload[relative], module.__file__, 'exec'), vars(module))
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
    torch = ModuleType('torch')
    torch.__file__ = str(root / 'shim/resources/torch/__init__.py')
    jt = ModuleType('jittor')
    jt.__file__ = str(site / 'jittor/__init__.py')
    context_module = modules['jittor.compat.torch.context']
    context = context_module.InstallContext()
    registry = context_module.ModuleRegistry()
    context.jittor_module = torch
    context.native_backend = jt
    context.registry = registry
    registry.root_module = torch
    registry.native_backend = jt
    torch._torch_compat_install_context = context
    torch._torch_compat_install_complete = True
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'jittor', jt)
    runtime = tmp_path / 'runtime'
    generated = runtime / 'site-packages'
    directory = generated / 'torch-2.11.0.dist-info'
    result = {'torch': torch, 'runtime_root': str(runtime), 'shim_site': str(generated)}
    modules['jittor.compat.shim.runtime']._status = SimpleNamespace(
        phase='active', active=True, result=result
    )
    monkeypatch.syspath_prepend(str(site))
    record = dict(
        backend='jittor',
        pid=os.getpid(),
        framework_identity=identities,
        framework_source_commit=pin,
        compat_source_commit=pin,
        recipe_versions={'torch': '2.7.1'},
    )

    def deploy():
        for relative, target in [
            ('shim/resources/torch/__init__.py', generated / 'torch/__init__.py'),
            ('shim/resources/torch_dist_info/METADATA', directory / 'METADATA'),
            ('shim/resources/torch_dist_info/top_level.txt', directory / 'top_level.txt'),
        ]:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)
        sys.path.insert(0, str(generated))

    return SimpleNamespace(
        site=site,
        root=root,
        real=real,
        runtime=runtime,
        generated=generated,
        directory=directory,
        context=context,
        registry=registry,
        torch=torch,
        jt=jt,
        modules=modules,
        result=result,
        record=record,
        config={'recipe_versions': {'torch': '2.7.1'}, 'package': 'host-fixture-integration'},
        deploy=deploy,
    )


def bind(item, state):
    item.deploy()
    runtime_context._bind_runtime_projection(item.record, state, (item.torch, item.jt))
