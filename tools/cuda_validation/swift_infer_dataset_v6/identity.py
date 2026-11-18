"""Portable, standard-library-only source and exact hot-cache admission gate."""
import hashlib
import importlib.metadata as metadata
import json
import os
import stat
import sys
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
SWIFT_RUNTIME_FILES = (
    'swift/dataset/preprocessor/core.py',
    'swift/pipelines/infer/infer.py',
    'swift/utils/io_utils.py',
)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def env_path(name):
    path = Path(os.environ[name]).resolve()
    assert path.exists(), f'{name} is missing'
    return path


def checked_relative(base, relative):
    path = Path(relative)
    assert not path.is_absolute() and '..' not in path.parts, 'nonportable manifest key'
    resolved = (base / path).resolve()
    assert resolved == base or base in resolved.parents, 'manifest escapes its root'
    return resolved


def verify_manifest(base, manifest):
    for relative, expected in manifest.items():
        path = checked_relative(base, relative)
        assert path.is_file(), f'missing frozen file: {relative}'
        assert path.stat().st_size == expected['bytes'], f'frozen size drift: {relative}'
        assert digest(path) == expected['sha256'], f'frozen bytes drift: {relative}'


def verify_source_and_package():
    state = env_path('SWIFT_DATASET_STATE_ROOT')
    source = json.loads((PACKAGE / 'source-manifest.json').read_text())
    package = json.loads((PACKAGE / 'package-manifest.json').read_text())
    verify_manifest(state, source['state_files'])
    verify_manifest(env_path('SWIFT_DATASET_MODEL'), source['model_files'])
    verify_manifest(PACKAGE, package['files'])
    assert metadata.version('datasets') == '3.6.0', 'Arrow schema version drift'
    installed = metadata.distribution('ms-swift')
    swift_source = env_path('SWIFT_DATASET_SWIFT_SOURCE')
    assert swift_source == checked_relative(state, source['swift_source_relative_path']), (
        'Swift source root differs from frozen state tree')
    for relative in SWIFT_RUNTIME_FILES:
        deployed = Path(installed.locate_file(relative)).resolve()
        pinned = checked_relative(swift_source, relative)
        assert deployed.is_file() and digest(deployed) == digest(pinned), (
            'installed Swift differs from pinned source: ' + relative)
    return len(source['state_files']) + len(source['model_files'])


def verify_cache():
    cache = env_path('SWIFT_DATASET_CACHE_ROOT')
    obj = json.loads((PACKAGE / 'cache-manifest.json').read_text())
    assert os.environ['SWIFT_DATASET_EXPECTED_CORE_SHA256'] == obj['expected_core_sha256'], (
        'expected core differs from frozen manifest')
    lock_rel = obj['lock_relative_path']
    lock = checked_relative(cache, lock_rel)
    st = lock.stat()
    assert stat.S_ISREG(st.st_mode), 'Jittor lock type drift'
    assert st.st_ino == int(os.environ['SWIFT_DATASET_LOCK_INODE']), 'Jittor lock inode drift'
    assert st.st_uid == int(os.environ['SWIFT_DATASET_LOCK_UID']), 'Jittor lock owner drift'
    assert st.st_gid == int(os.environ['SWIFT_DATASET_LOCK_GID']), 'Jittor lock group drift'
    assert stat.S_IMODE(st.st_mode) == int(os.environ['SWIFT_DATASET_LOCK_MODE'], 8), 'Jittor lock mode drift'
    files = {str(p.relative_to(cache)) for p in cache.rglob('*') if p.is_file()}
    assert files == set(obj['nonlock_files']) | {lock_rel}, 'hot cache path addition/deletion'
    verify_manifest(cache, obj['nonlock_files'])
    return cache, len(obj['nonlock_files'])


def check(phase, runtime_path=None):
    source_count = verify_source_and_package()
    cache, cache_count = verify_cache()
    if phase == 'after':
        report = json.loads(Path(runtime_path).read_text())
        core = report['jittor_core_binary']
        path = Path(core['path']).resolve()
        assert path.is_file() and cache in path.parents, 'loaded core outside exact cache'
        assert digest(path) == core['sha256'], 'loaded core receipt differs from bytes'
        assert core['sha256'] == os.environ['SWIFT_DATASET_EXPECTED_CORE_SHA256'], 'core identity drift'
        assert report['status'] == 'passed' and report['fallback_delta'] == 0
    else:
        assert phase == 'before', 'unknown phase'
    return {'status': 'PASS', 'phase': phase, 'source_files': source_count,
            'cache_nonlock_files': cache_count, 'one_pinned_mutable_jittor_lock': True}


if __name__ == '__main__':
    print(json.dumps(check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None), sort_keys=True))
