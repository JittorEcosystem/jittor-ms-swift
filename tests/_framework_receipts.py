"""Filesystem fixtures for package discovery and projection checks.

Only framework_receipts writes a complete RECORD with file digests. The
smaller fixtures retain their distinct WHEEL, REQUESTED and RECORD inputs.
"""

import base64
import csv
import hashlib
from importlib.metadata import PathDistribution
import io
import json
from pathlib import Path


def framework_receipts(site, pin):
    from protocol_runtime import _distribution_identity

    site = Path(site)
    identities = {}
    for name, module in (('jittor', 'jittor/__init__.py'), ('jittor-compat', 'jittor/compat/__init__.py')):
        relative = name.replace('-', '_') + '-2.0.0.dist-info'
        directory = site / relative
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            module: b'# Host-only fixture, never imported\n',
            relative + '/METADATA': ('Name: %s\nVersion: 2.0.0\n' % name).encode(),
            relative + '/direct_url.json': json.dumps(
                {'url': 'https://github.com/Jittor/jittor.git', 'vcs_info': {'vcs': 'git', 'commit_id': pin}}
            ).encode(),
        }
        rows = []
        for filename, data in payload.items():
            path = site / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            hashed = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
            rows.append((filename, 'sha256=' + hashed, str(len(data))))
        rows.append((relative + '/RECORD', '', ''))
        stream = io.StringIO()
        csv.writer(stream).writerows(rows)
        (directory / 'RECORD').write_text(stream.getvalue(), encoding='utf-8', newline='')
        identities[name] = _distribution_identity(name, site / module, pin, dist=PathDistribution(directory))
    return identities


def distribution(root, name, version):
    directory = root / (name.replace('-', '_') + '-' + version + '.dist-info')
    directory.mkdir(parents=True)
    (directory / 'METADATA').write_bytes(f'Name: {name}\nVersion: {version}\n'.encode())
    (directory / 'RECORD').write_bytes(b'package.py,sha256=fixture,7\n')
    (directory / 'INSTALLER').write_bytes(b'pip\n')
    (directory / 'WHEEL').write_bytes(b'Wheel-Version: 1.0\n')
    (directory / 'REQUESTED').write_bytes(b'')
    return directory


def metadata(root, version='2.7.1', *, name='torch', directory=None):
    path = root / (directory or name.replace('-', '_') + '-' + version + '.dist-info')
    path.mkdir(parents=True)
    (path / 'METADATA').write_text('Name: ' + name + '\nVersion: ' + version + '\n', encoding='utf-8')
    (path / 'RECORD').write_text('actual.py,sha256=real-filesystem-fixture,1\n', encoding='utf-8')
    (path / 'INSTALLER').write_text('pip\n', encoding='utf-8')
    return path
