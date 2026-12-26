"""Real temporary installation metadata; synthetic reports grant no device support."""
from contextlib import contextmanager
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_upstream_tests as runner
import runtime_context as runtime
import unit_evidence


ROOT = Path(__file__).resolve().parents[1]
NODE = 'tests/utils/test_teacher_advantage.py::test_local_fixture'


def distribution(root, name, version):
    directory = root / (name.replace('-', '_') + '-' + version + '.dist-info')
    directory.mkdir(parents=True)
    (directory/'METADATA').write_bytes(f'Name: {name}\nVersion: {version}\n'.encode())
    (directory/'RECORD').write_bytes(b'package.py,sha256=fixture,7\n')
    (directory/'INSTALLER').write_bytes(b'pip\n')
    (directory/'WHEEL').write_bytes(b'Wheel-Version: 1.0\n')
    (directory/'REQUESTED').write_bytes(b'')
    return directory


@pytest.fixture
def installed(tmp_path, monkeypatch):
    config = json.loads((ROOT/'compatibility.json').read_bytes())
    versions = dict(config['recipe_versions'])
    versions.update({'jittor-ms-swift': config['version'], 'torch': '2.7.1', 'torch-npu': '2.7.1',
                     'jittor': '2.0.2', 'jittor-compat': '2.0.2', 'modelscope': '1.40.3',
                     'huggingface-hub': '0.36.2', 'tokenizers': '0.22.2'})
    paths = {name: distribution(tmp_path/'site', name, version) for name, version in versions.items()}

    monkeypatch.syspath_prepend(str(tmp_path/'site'))
    return SimpleNamespace(config=config, paths=paths, root=tmp_path)


def remove_metadata(directory):
    for path in directory.iterdir():
        path.unlink()
    directory.rmdir()


@pytest.mark.parametrize('filename', ['METADATA', 'RECORD', 'direct_url.json', 'INSTALLER', 'WHEEL', 'REQUESTED'])
def test_same_version_metadata_changes_cannot_pass(installed, filename):
    path = installed.paths['transformers']/filename
    if not path.exists():
        path.write_bytes(b'{"url":"https://user:initial-secret@example.invalid/source"}\n')
    record = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(installed.config, record):
            with path.open('ab') as stream:
                stream.write(b'\nchanged-metadata\n')
    assert record['recipe_versions_before'] == record['recipe_versions_after']
    assert record['installation_identity_verified'] is False
    assert 'transformers' in record['installation_identity_changes']
    assert record['installation_identity_before']['transformers']['metadata_files'][filename] != record['installation_identity_after']['transformers']['metadata_files'][filename]
    assert 'initial-secret' not in json.dumps(record)


def test_same_version_root_replacement_is_visible(installed,monkeypatch):
    record = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(installed.config, record):
            installed.paths['transformers'] = distribution(installed.root/'replacement', 'transformers', installed.config['recipe_versions']['transformers'])
            monkeypatch.syspath_prepend(str(installed.root/'replacement'))
    assert record['recipe_versions_before'] == record['recipe_versions_after']
    assert 'installation_root' in record['installation_identity_changes']['transformers']


@pytest.mark.parametrize('change', ['remove', 'replace-identical'])
def test_record_removal_or_same_bytes_reinstallation_is_visible(installed, change):
    record = {}
    path = installed.paths['transformers']/'RECORD'
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(installed.config, record):
            if change == 'remove':
                path.unlink()
            else:
                other = path.with_name('replacement-record')
                other.write_bytes(path.read_bytes())
                other.replace(path)
    before = record['installation_identity_before']['transformers']['metadata_files']['RECORD']
    after = record['installation_identity_after']['transformers']['metadata_files']['RECORD']
    assert change == 'remove' and after is None or before['sha256'] == after['sha256']
    assert before != after


def test_optional_absence_and_unrelated_host_distribution_do_not_fail(installed):
    record = {}
    with runtime._installation_guard(installed.config, record):
        distribution(installed.root/'site', 'unrelated-host-tool', '1.0')
    assert record['installation_identity_before']['math-verify'] is None
    assert record['installation_identity_after']['math-verify'] is None
    assert record['installation_identity_verified'] is True
    assert record['installation_identity_changes'] == {}


@pytest.mark.parametrize('change', ['appear', 'disappear'])
def test_optional_dependency_installation_changes_fail(installed, change):
    if change == 'disappear':
        installed.paths['math-verify'] = distribution(installed.root/'site', 'math-verify', '0.8.0')
    record = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(installed.config, record):
            if change == 'appear':
                installed.paths['math-verify'] = distribution(installed.root/'site', 'math-verify', '0.8.0')
            else:
                remove_metadata(installed.paths.pop('math-verify'))
    assert record['installation_identity_changes']['math-verify'] == ('appeared' if change == 'appear' else 'disappeared')


def test_exception_keeps_original_and_after_metadata_facts(installed):
    original = ValueError('original fixture failure')
    record = {}
    with pytest.raises(ValueError) as captured:
        with runtime._installation_guard(installed.config, record):
            (installed.paths['tokenizers']/'RECORD').write_bytes(b'changed\n')
            raise original
    assert captured.value is original
    assert record['installation_identity_after']['tokenizers']
    assert record['installation_identity_verified'] is False
    assert record['runtime_guard_errors'][0]['guard'] == 'installation_identity'


def test_unreadable_metadata_fails_without_leaking_exception_text(installed, monkeypatch):
    original = runtime._metadata_file
    record = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(installed.config, record):
            def unreadable(path):
                if path == installed.paths['transformers']/'RECORD':
                    raise OSError('https://user:private-secret@example.invalid/')
                return original(path)
            monkeypatch.setattr(runtime, '_metadata_file', unreadable)
    assert record['installation_identity_errors']['after']['transformers'] == {'error_type': 'OSError'}
    assert 'private-secret' not in json.dumps(record)


def test_bootstrap_failure_still_updates_shared_record(installed, monkeypatch):
    @contextmanager
    def bootstrap(*args):
        (installed.paths['huggingface-hub']/'RECORD').write_bytes(b'bootstrap change\n')
        raise LookupError('original bootstrap failure')
        yield  # pragma: no cover
    monkeypatch.setattr(runtime, '_runtime_body', bootstrap)
    record = {}
    with pytest.raises(LookupError, match='original bootstrap failure'):
        with runtime.runtime('torch', 'cpu', 'ms-swift', '4.5.2', record):
            pytest.fail('bootstrap failure must not yield')
    assert record['installation_identity_before']['huggingface-hub']
    assert record['installation_identity_after']['huggingface-hub']
    assert record['installation_identity_verified'] is False


@pytest.mark.parametrize('backend,device,missing', [('torch', 'cpu', 'torch'),
    ('torch', 'ascend', 'torch-npu'), ('jittor', 'cpu', 'jittor-compat')])
def test_active_framework_metadata_is_required_even_before_bootstrap(installed, backend, device, missing):
    remove_metadata(installed.paths.pop(missing))
    # This test's missing framework must not fall through to a developer's
    # unrelated real installation; bootstrap is rejected before imports.
    original=sys.path
    sys.path=[str(installed.root/'site')]
    record = {}
    try:
        with pytest.raises(RuntimeError, match='Missing required runtime installation metadata'):
            with runtime.runtime(backend, device, 'ms-swift', '4.5.2', record):
                pytest.fail('missing framework metadata must not reach bootstrap')
    finally:
        sys.path=original
    assert missing in record['installation_identity_required']
    assert record['installation_identity_before'][missing] is None
    assert record['installation_identity_after'][missing] is None
    assert record['installation_identity_verified'] is False


def configure_worker(monkeypatch, installed, mutate, *, pytest_status=0, failure=None):
    @contextmanager
    def backend(backend, device, library, version, config, profile, record):
        record['recipe_versions'] = dict(config['recipe_versions'])
        yield SimpleNamespace(Tensor=type('HostContractTensor', (), {})), None, record

    class HostTracer:
        def __init__(self, *args):
            self.placements = {}
        def record_lifecycle(self, *args):
            pass

    def pytest_main(arguments, plugins):
        plugin = plugins[0]
        plugin.pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid=NODE)]))
        for phase in ('setup', 'call', 'teardown'):
            plugin.pytest_runtest_logreport(SimpleNamespace(nodeid=NODE, when=phase,
                outcome='failed' if pytest_status and phase == 'call' else 'passed',
                wasxfail=None, longrepr=None))
        if mutate:
            (installed.paths['transformers']/'RECORD').write_bytes(b'changed same-version receipt\n')
        if failure is not None:
            raise failure
        return pytest_status

    monkeypatch.setattr(runtime, '_runtime_body', backend)
    monkeypatch.setattr(unit_evidence, 'NodeEvidence', HostTracer)
    monkeypatch.setattr(pytest, 'main', pytest_main)


@pytest.mark.parametrize('status', [0, 1])
def test_pytest_reports_and_status_survive_metadata_exit_failure(installed, monkeypatch, status):
    configure_worker(monkeypatch, installed, True, pytest_status=status)
    output = installed.root/'worker.json'
    with pytest.raises(RuntimeError, match='installation identity changed'):
        runner.execute('torch', 'cpu', output, [NODE])
    record = json.loads(output.read_bytes())
    assert record['pytest_exit_code'] == status
    assert len(record['reports']) == 3
    assert record['reports'][1]['outcome'] == ('failed' if status else 'passed')
    assert record['exit_code'] != 0 and record['installation_identity_verified'] is False
    assert record['installation_identity_after']['transformers']


def test_pytest_exception_is_primary_and_after_facts_are_written(installed, monkeypatch):
    configure_worker(monkeypatch, installed, True, failure=ValueError('original pytest failure'))
    output = installed.root/'worker.json'
    with pytest.raises(ValueError, match='original pytest failure'):
        runner.execute('torch', 'cpu', output, [NODE])
    record = json.loads(output.read_bytes())
    assert record['error_type'] == 'ValueError' and record['error'] == 'original pytest failure'
    assert len(record['reports']) == 3 and record['runtime_guard_errors']
    assert record['installation_identity_verified'] is False


@pytest.mark.parametrize('lie', ['changed-flag', 'changed-map', 'untyped-flag', 'missing-scope'])
def test_launcher_rejects_zero_exit_with_contradictory_metadata(installed, monkeypatch, lie):
    record = {}
    with runtime._installation_guard(installed.config, record):
        record['recipe_versions'] = dict(installed.config['recipe_versions'])
    assert runtime.installation_receipt_valid(record)
    if lie == 'changed-flag':
        record['installation_identity_verified'] = False
    elif lie == 'changed-map':
        record['installation_identity_after']['transformers']['version'] = '4.48.3'
    elif lie == 'untyped-flag':
        record['installation_identity_verified'] = 1
    else:
        del record['installation_identity_scope']
    output = installed.root/'parent.json'
    monkeypatch.setattr(runner.sys, 'argv', ['runner', '--backend', 'torch', '--device', 'cpu',
        '--node', NODE.split('::')[0], '--output', str(output)])

    def launch(command, **kwargs):
        worker = Path(json.loads(command[-1])[2])
        worker.write_bytes(json.dumps(dict(record, exit_code=0,
            reports=[{'nodeid': NODE, 'when': 'call', 'outcome': 'passed'}])).encode())
        return dict(returncode=0, worker_process_exit_code=0, error=None, error_type=None,
                    process_control={'closed': True})

    monkeypatch.setattr(runner, 'run_worker', launch)
    assert runner.main() != 0
    final = json.loads(output.read_bytes())
    assert final['worker_reported_exit_code'] == final['worker_process_exit_code'] == 0
    assert final['exit_code'] == final['launcher_exit_code'] == 1
    assert final['reports'][0]['outcome'] == 'passed'
    raw = Path(final['worker_receipt']['path']).read_bytes()
    assert final['worker_receipt']['sha256'] == hashlib.sha256(raw).hexdigest()
    assert json.loads(raw)['exit_code'] == 0
