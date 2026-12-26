"""Retain reviewed original diagnostic files without changing official tests."""
import hashlib
import os
from pathlib import Path
import stat


OUTPUTS = {'tests/general/test_arch.py': ('model_arch.jsonl',)}
SCOPE = ('Original generated diagnostics only. A successful call does not establish '
         'successful configuration downloads, architecture correctness or device support.')


def expected_outputs(nodes):
    return sorted({name for node in nodes for name in OUTPUTS.get(node.split('::', 1)[0], ())})


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def capture(work, directory, nodes):
    names = expected_outputs(nodes)
    if not names:
        return None
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir(exist_ok=False)
    receipt = {'schema_version': 1, 'observer_sha256': _digest(__file__),
               'directory': str(directory.resolve()), 'files': {}, 'scope': SCOPE}
    for name in names:
        source, target = Path(work) / name, directory / name
        try:
            before = source.lstat()
        except FileNotFoundError:
            receipt['files'][name] = {'status': 'absent'}
            continue
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('Generated diagnostic must be a regular file: ' + name)
        descriptor = os.open(source, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0))
        with os.fdopen(descriptor, 'rb') as incoming, target.open('xb') as outgoing:
            if _identity(os.fstat(incoming.fileno())) != _identity(before):
                raise ValueError('Generated diagnostic changed before retention: ' + name)
            digest, size = hashlib.sha256(), 0
            for chunk in iter(lambda: incoming.read(1024 * 1024), b''):
                outgoing.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            if (_identity(os.fstat(incoming.fileno())) != _identity(before)
                    or _identity(source.lstat()) != _identity(before) or size != before.st_size):
                raise ValueError('Generated diagnostic changed during retention: ' + name)
        receipt['files'][name] = {'status': 'retained', 'bytes': size, 'sha256': digest.hexdigest()}
    receipt['verified'] = True
    return receipt


def verify_record(record):
    names = expected_outputs(record.get('selected_nodes', []))
    value = record.get('generated_outputs')
    if not names:
        if value is not None:
            raise ValueError('Unexpected generated diagnostic receipt')
        return None
    if (not isinstance(value, dict) or value.get('schema_version') != 1
            or value.get('verified') is not True or value.get('scope') != SCOPE
            or value.get('observer_sha256') != _digest(__file__)
            or not isinstance(value.get('files'), dict) or sorted(value['files']) != names):
        raise ValueError('Missing or invalid generated diagnostic retention receipt')
    directory = Path(value.get('directory', ''))
    if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
        raise ValueError('Generated diagnostic directory is unavailable or aliased')
    for name in names:
        row, path = value['files'][name], directory / name
        if row == {'status': 'absent'}:
            if path.exists() or path.is_symlink():
                raise ValueError('Absent generated diagnostic has a retained payload')
        elif (not isinstance(row, dict) or row.get('status') != 'retained'
              or type(row.get('bytes')) is not int or row['bytes'] < 0
              or not path.is_file() or path.is_symlink()
              or path.stat().st_size != row['bytes'] or _digest(path) != row.get('sha256')):
            raise ValueError('Retained generated diagnostic payload is missing or changed')
    return value
