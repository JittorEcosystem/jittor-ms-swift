"""No-framework positive and negative checks for the portable handoff package."""
import ast
import json
import os
import stat
import subprocess
import tempfile
from pathlib import Path

import identity


PACKAGE = Path(__file__).resolve().parent


def must_fail(fn):
    try:
        fn()
    except (AssertionError, FileNotFoundError, KeyError):
        return
    raise AssertionError('negative case was admitted')


def main():
    test = (PACKAGE / 'tests/test_public_swift_infer_local_dataset_cuda.py').read_text()
    runner = (PACKAGE / 'run.sh').read_text()
    ast.parse(test)
    ast.parse((PACKAGE / 'guard/sitecustomize.py').read_text())
    ast.parse((PACKAGE / 'identity.py').read_text())
    subprocess.run(['bash', '-n', str(PACKAGE / 'run.sh')], check=True)
    required = (
        "row['messages'][0] == {'role': 'user', 'content': prompt, 'loss': None, 'loss_scale': None}",
        "runtime['parameter_devices'] == {'cuda:0': 338}",
        "runtime['fallback_delta'] == 0",
        "runtime['model_class'].endswith('.Qwen2ForCausalLM')",
        "runtime['entrypoint_hook'] == 'swift.pipelines.infer_main'",
        "runtime['jittor_core_binary']['sha256'] == os.environ['SWIFT_DATASET_EXPECTED_CORE_SHA256']",
        "assert len(rows) == 2",
    )
    assert all(item in test for item in required)
    assert 'flock -n 9' in runner and 'identity.py" before' in runner
    assert 'identity.py" after' in runner and '--junitxml=' in runner
    assert 'junit_gate.py"' in runner and 'pool.py run' not in runner
    source = json.loads((PACKAGE / 'source-manifest.json').read_text())
    cache = json.loads((PACKAGE / 'cache-manifest.json').read_text())
    assert len(source['state_files']) == 1233 and len(source['model_files']) == 9
    assert len(cache['nonlock_files']) == 1428
    assert cache['expected_core_sha256'] == '4ab2e00a741a97e87db273ebac87370da1fb3ba45deee37b8946dd6a02a2ffbf'
    for path in PACKAGE.rglob('*'):
        if path.is_file():
            assert path.suffix not in ('.safetensors', '.gguf', '.pt', '.pth')
            if path.suffix in ('.py', '.sh', '.json', '.md', '.jsonl'):
                text = path.read_text()
                assert ('/' + 'home/') not in text and ('/' + '_state/') not in text, path
    positives = 5
    negatives = 0

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        file = base / 'file'; file.write_bytes(b'good')
        manifest = {'file': {'sha256': identity.digest(file), 'bytes': 4}}
        identity.verify_manifest(base, manifest)
        positives += 1
        for changed in ({'file': {'sha256': '0' * 64, 'bytes': 4}},
                        {'file': {'sha256': manifest['file']['sha256'], 'bytes': 5}},
                        {'missing': manifest['file']},
                        {'../outside': manifest['file']},
                        {'/absolute': manifest['file']}):
            must_fail(lambda changed=changed: identity.verify_manifest(base, changed))
            negatives += 1
        cache_root = base / 'cache'; cache_root.mkdir()
        lock = cache_root / 'jittor.lock'; lock.write_text('original lock')
        kernel = cache_root / 'kernel.op.so'; kernel.write_text('kernel')
        pkg = base / 'pkg'; pkg.mkdir()
        (pkg / 'cache-manifest.json').write_text(json.dumps({
            'expected_core_sha256': 'core', 'lock_relative_path': 'jittor.lock',
            'nonlock_files': {'kernel.op.so': {'sha256': identity.digest(kernel), 'bytes': 6}},
        }))
        previous_package = identity.PACKAGE
        previous_env = {key: os.environ.get(key) for key in (
            'SWIFT_DATASET_CACHE_ROOT', 'SWIFT_DATASET_LOCK_INODE',
            'SWIFT_DATASET_LOCK_UID', 'SWIFT_DATASET_LOCK_GID',
            'SWIFT_DATASET_LOCK_MODE', 'SWIFT_DATASET_EXPECTED_CORE_SHA256')}
        try:
            identity.PACKAGE = pkg
            os.environ.update({'SWIFT_DATASET_CACHE_ROOT': str(cache_root),
                               'SWIFT_DATASET_LOCK_INODE': str(lock.stat().st_ino),
                               'SWIFT_DATASET_LOCK_UID': str(lock.stat().st_uid),
                               'SWIFT_DATASET_LOCK_GID': str(lock.stat().st_gid),
                               'SWIFT_DATASET_LOCK_MODE': oct(stat.S_IMODE(lock.stat().st_mode)),
                               'SWIFT_DATASET_EXPECTED_CORE_SHA256': 'core'})
            assert identity.verify_cache()[1] == 1
            positives += 1
            kernel.write_text('tamper')
            must_fail(identity.verify_cache); negatives += 1
            kernel.write_text('kernel')
            extra = cache_root / 'foreign.op.so'; extra.write_text('extra')
            must_fail(identity.verify_cache); negatives += 1
            extra.unlink()
            kernel.unlink()
            must_fail(identity.verify_cache); negatives += 1
            kernel.write_text('kernel')
            for key, wrong in (('SWIFT_DATASET_LOCK_INODE', '0'),
                               ('SWIFT_DATASET_LOCK_UID', '-1'),
                               ('SWIFT_DATASET_EXPECTED_CORE_SHA256', 'wrong')):
                old = os.environ[key]; os.environ[key] = wrong
                must_fail(identity.verify_cache); negatives += 1
                os.environ[key] = old
        finally:
            identity.PACKAGE = previous_package
            for key, old in previous_env.items():
                if old is None: os.environ.pop(key, None)
                else: os.environ[key] = old
    print(json.dumps({'status': 'PASS', 'positive': positives,
                      'negative': negatives, 'framework_imported': False}, sort_keys=True))


if __name__ == '__main__':
    main()
