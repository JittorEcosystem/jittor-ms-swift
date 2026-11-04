import hashlib, importlib.metadata, importlib.util, json, os, sys
from pathlib import Path
source = Path('/home/xinshen/_state/jittor-ms-swift-cuda-20261102/source-audit/CUDA-02/checkout')
sys.path.insert(0, str(source / 'tools' / 'training'))
from _ecosystem_runner import _import_torch

torch = _import_torch('jittor')
import jittor as jt
sys.path.insert(0, str(source / 'tools'))
sys.path.insert(0, str(source / 'tools' / 'training'))
from runtime_context import verify_backend, verify_device, synchronize
from protocol_runtime import framework_identity
from upstream_inventory import verify_installed, SNAPSHOT

assert importlib.metadata.version('ms-swift') == '4.5.2'
config = json.loads((source / 'compatibility.json').read_text())
recipe = {name: importlib.metadata.version(name) for name in config['recipe_versions']}
assert recipe == config['recipe_versions'], recipe
verify_backend(torch, 'jittor', jt)
swift_origin = Path(importlib.util.find_spec('swift').origin).resolve().parent
assert SNAPSHOT not in (swift_origin, *swift_origin.parents)
swift_hashes = verify_installed(swift_origin)
framework = framework_identity()
assert all(x['commit'] == config['framework_source_commit'] for x in framework.values())

scope = jt.runtime.scope(use_cuda=1, backend_fallback='error')
with scope:
    before = int(jt.core.backend_fallback_count())
    probe = torch.ones(2, device='cuda').sum()
    verify_device(probe, 'cuda')
    synchronize(torch, jt, 'cuda')
    record = {
        'backend': 'jittor', 'device': 'cuda', 'library': 'ms-swift', 'library_version': '4.5.2',
        'torch_version': torch.__version__, 'jittor_version': jt.__version__, 'probe_device': str(probe.device),
        'hardware': torch.cuda.get_device_name(), 'recipe_versions': recipe,
        'upstream_package_dir': str(swift_origin), 'upstream_source_sha256': swift_hashes,
        'framework_identity': framework, 'framework_source_commit': config['framework_source_commit'],
        'fallback_before': before, 'placement_scope': 'CUDA runtime and fallback-error scope encloses pytest in parent process.'
    }
    Path(os.environ['CUDA02_TEST_OUT']).write_text(json.dumps(record, indent=2) + '\n')
    import pytest
    test = '/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-02/official-tests/test_transformers_engine_local.py'
    code = pytest.main(['-p', 'no:cacheprovider', '-q', test+'::test_batch_infer', test+'::test_stream_infer', test+'::test_single_infer_with_system'])
    synchronize(torch, jt, 'cuda')
    record['upstream_source_after_sha256'] = verify_installed(Path(importlib.util.find_spec('swift').origin).resolve().parent)
    record['fallback_after'] = int(jt.core.backend_fallback_count())
    assert record['upstream_source_after_sha256'] == swift_hashes
    assert record['fallback_after'] == before
raise SystemExit(code)
