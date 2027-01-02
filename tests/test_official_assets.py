"""Host-only original YAML contract and strict official-input materialization."""

import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

import run_upstream_tests as runner
import test_materializer as assets
from upstream_inventory import ROOT, SNAPSHOT, inventory
from _installation_receipts import host_installation_receipt

RAY = 'tests/megatron/test_ray_gkd.py'
OTHER = 'tests/general/test_sampler_engine_kwargs.py'


def original_yaml_contract(test_file):
    text = test_file.read_text(encoding='utf-8')
    function = next(
        n
        for n in ast.parse(text).body
        if isinstance(n, ast.FunctionDef) and n.name == 'test_example_yaml_config_contracts'
    )
    source = ast.get_source_segment(text, function)
    namespace = {'__file__': str(test_file)}
    exec(compile(source, str(test_file), 'exec'), namespace)
    return namespace[function.name]


@pytest.fixture
def source_repo(tmp_path):
    root = tmp_path / 'source'
    root.mkdir()
    for relative in [assets.MANIFEST, 'upstream/lock.json', assets.LICENSE]:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    shutil.copytree(ROOT / assets.PAYLOAD, root / assets.PAYLOAD)
    return root


def edit_manifest(root, change):
    path = root / assets.MANIFEST
    data = json.loads(path.read_text(encoding='utf-8'))
    change(data)
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8', newline='\n')


def test_original_yaml_contract_reproduces_old_layout_failure(tmp_path):
    # Compile only the exact original function; never execute the original
    # module imports (Torch/Ray/Megatron) or manufacture their replacements.
    shutil.copytree(SNAPSHOT / 'tests', tmp_path / 'tests')
    before = set(sys.modules)
    with pytest.raises(FileNotFoundError, match='rollout_colocate_teacher_standalone.yaml'):
        original_yaml_contract(tmp_path / RAY)()
    assert not ({'torch', 'swift', 'jittor'} & (set(sys.modules) - before))


def test_original_yaml_contract_passes_with_exact_external_assets(tmp_path):
    before_tests = inventory(SNAPSHOT / 'tests')
    receipt = assets.materialize_tests(tmp_path, [RAY])
    before = set(sys.modules)
    original_yaml_contract(tmp_path / RAY)()
    assert not ({'torch', 'swift', 'jittor'} & (set(sys.modules) - before))
    assert assets.verify_materialized_assets(tmp_path, [RAY], expected=receipt) == receipt
    assert inventory(tmp_path / 'tests') == before_tests == inventory(SNAPSHOT / 'tests')
    assert set(receipt['copied_assets_sha256']) == set(assets.ASSETS) | {'LICENSE'}
    assert not (tmp_path / 'swift').exists() and not (tmp_path / 'source').exists()
    assert (tmp_path / RAY).read_bytes() == (SNAPSHOT / RAY).read_bytes()


def test_unrelated_test_selection_does_not_copy_optional_assets(tmp_path):
    receipt = assets.materialize_tests(tmp_path, [OTHER])
    assert not (tmp_path / 'examples').exists()
    assert receipt['copied_assets_sha256'] == {}
    assert receipt['upstream_commit'] == assets.SOURCE_COMMIT
    assert assets.MANIFEST in receipt['source_sha256']


@pytest.mark.parametrize(
    'fault',
    ['payload', 'missing', 'extra', 'pin', 'repository', 'consumer', 'blob', 'size', 'license', 'resigned'],
)
def test_source_asset_faults_are_rejected(source_repo, fault):
    first = assets.ASSETS[0]
    payload = source_repo / assets.PAYLOAD / first
    if fault == 'payload':
        payload.write_bytes(b'changed')
    elif fault == 'missing':
        payload.unlink()
    elif fault == 'extra':
        (payload.parent / 'extra.yaml').write_text('extra: true\n', encoding='utf-8')
    elif fault == 'pin':
        edit_manifest(source_repo, lambda m: m.update(commit='0' * 40))
    elif fault == 'repository':
        edit_manifest(source_repo, lambda m: m.update(repository='https://example.invalid/other'))
    elif fault == 'consumer':
        edit_manifest(source_repo, lambda m: m['consumers'].update({OTHER: list(assets.ASSETS)}))
    elif fault == 'blob':
        edit_manifest(source_repo, lambda m: m['files'][first].update(git_blob_sha1='0' * 40))
    elif fault == 'size':
        edit_manifest(source_repo, lambda m: m['files'][first].update(size_bytes=1))
    elif fault == 'license':
        (source_repo / assets.LICENSE).write_text('not the original license', encoding='utf-8')
    elif fault == 'resigned':
        raw = b'model: forged\n'
        payload.write_bytes(raw)
        edit_manifest(
            source_repo,
            lambda m: m['files'][first].update(
                sha256=hashlib.sha256(raw).hexdigest(), git_blob_sha1=assets._blob(raw), size_bytes=len(raw)
            ),
        )
    with pytest.raises(ValueError):
        assets.check_sources(source_repo)


@pytest.mark.parametrize(
    'path', ['../outside.yaml', '/absolute.yaml', 'C:/absolute.yaml', 'examples\\escaped.yaml']
)
def test_manifest_cannot_redirect_source_or_destination(source_repo, path):
    edit_manifest(source_repo, lambda m: m['files'].update({path: m['files'].pop(assets.ASSETS[0])}))
    with pytest.raises(ValueError, match='asset set/path'):
        assets.check_sources(source_repo)


def test_duplicate_manifest_keys_are_rejected(source_repo):
    path = source_repo / assets.MANIFEST
    path.write_text('{"schema_version":1,"schema_version":1}', encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate'):
        assets.check_sources(source_repo)


@pytest.mark.parametrize('parent', [False, True])
def test_source_symlink_rejected_even_for_matching_bytes(source_repo, parent):
    if parent:
        path = source_repo / assets.PAYLOAD
        saved = source_repo / 'saved-payload'
        assert path.resolve().is_relative_to(source_repo.resolve())
        assert saved.resolve().is_relative_to(source_repo.resolve())
        path.rename(saved)
    else:
        path = source_repo / assets.PAYLOAD / assets.ASSETS[0]
        saved = source_repo / 'matching.yaml'
        saved.write_bytes(path.read_bytes())
        path.unlink()
    try:
        path.symlink_to(saved, target_is_directory=parent)
    except OSError as error:
        pytest.skip('Symlink creation unavailable: ' + str(error))
    with pytest.raises(ValueError, match='Symlink'):
        assets.check_sources(source_repo)


def test_destination_requires_empty_external_directory(tmp_path):
    marker = tmp_path / 'keep'
    marker.write_text('keep', encoding='utf-8')
    with pytest.raises(ValueError, match='empty external'):
        assets.materialize_tests(tmp_path, [RAY])
    assert marker.read_text(encoding='utf-8') == 'keep'
    with pytest.raises(ValueError, match='empty external'):
        assets.materialize_tests(ROOT / 'upstream', [RAY])


@pytest.mark.parametrize('fault', ['modified', 'missing', 'extra', 'license', 'symlink'])
def test_copied_input_faults_fail_before_after_guard(tmp_path, fault):
    destination = tmp_path / 'external'
    receipt = assets.materialize_tests(destination, [RAY])
    path = destination / assets.ASSETS[0]
    if fault == 'modified':
        path.write_text('changed: true\n', encoding='utf-8')
    elif fault == 'missing':
        path.unlink()
    elif fault == 'extra':
        (path.parent / 'unreviewed.yaml').write_text('x: 1\n', encoding='utf-8')
    elif fault == 'license':
        (destination / 'LICENSE').write_text('changed', encoding='utf-8')
    elif fault == 'symlink':
        saved = tmp_path / 'matching.yaml'
        saved.write_bytes(path.read_bytes())
        path.unlink()
        try:
            path.symlink_to(saved)
        except OSError as error:
            pytest.skip('Symlink creation unavailable: ' + str(error))
    with pytest.raises(ValueError):
        assets.verify_materialized_assets(destination, [RAY], expected=receipt)


def test_after_asset_failure_preserves_failed_parent_and_original_worker(tmp_path, monkeypatch):
    output = tmp_path / 'parent.json'
    monkeypatch.setattr(
        runner.sys,
        'argv',
        ['runner', '--backend', 'torch', '--device', 'cpu', '--node', RAY, '--output', str(output)],
    )

    def worker(command, **kwargs):
        receipt = host_installation_receipt(tmp_path)
        Path(json.loads(command[-1])[2]).write_text(
            json.dumps(dict(receipt, exit_code=0, kind='official-tests')), encoding='utf-8'
        )
        (Path(kwargs['cwd']) / assets.ASSETS[0]).write_bytes(b'changed after worker wrote success')
        return dict(
            returncode=0,
            worker_process_exit_code=0,
            error=None,
            error_type=None,
            process_control={'closed': True},
        )

    monkeypatch.setattr(runner, 'run_worker', worker)
    assert runner.main() != 0
    record = json.loads(output.read_text(encoding='utf-8'))
    assert record['launcher_exit_code'] == record['exit_code'] == 1
    assert record['worker_reported_exit_code'] == 0
    assert 'before' in record['test_materialization'] and 'after' not in record['test_materialization']
    raw = Path(record['worker_receipt']['path']).read_bytes()
    assert json.loads(raw)['exit_code'] == 0
    assert hashlib.sha256(raw).hexdigest() == record['worker_receipt']['sha256']


def test_worker_final_asset_failure_is_written_and_rethrown(tmp_path, monkeypatch):
    output = tmp_path / 'worker.json'
    calls = []

    def reject(*args, **kwargs):
        calls.append(True)
        raise ValueError('host fixture missing materialized assets')

    monkeypatch.setattr(runner, 'verify_materialized_assets', reject)
    # A source failure avoids all framework imports, while the finally guard
    # must still preserve the original failure and its raw evidence JSON.
    monkeypatch.setattr(runner, 'check', lambda: (_ for _ in ()).throw(ValueError('original source failure')))
    with pytest.raises(ValueError, match='original source failure'):
        runner.execute('torch', 'cpu', output, [RAY])
    record = json.loads(output.read_text(encoding='utf-8'))
    assert record['exit_code'] == 1 and record['error'] == 'original source failure'
    assert record['test_asset_errors'] and calls
    assert 'tools/test_materializer.py' in record['measurement_source_sha256']
    assert assets.MANIFEST in record['measurement_source_sha256']


def test_worker_after_guard_overrides_nominal_collection_success(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import runtime_context

    output = tmp_path / 'worker.json'
    calls = []
    real = runner.verify_materialized_assets

    @contextmanager
    def runtime(*args):
        yield SimpleNamespace(Tensor=type('Tensor', (), {})), None, {}

    def verify(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            return real(*args, **kwargs)
        raise ValueError('host fixture after-asset failure')

    def collect(arguments, plugins):
        plugins[0].pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid=OTHER)]))
        return 0

    monkeypatch.setattr(runtime_context, 'runtime', runtime)
    monkeypatch.setattr(pytest, 'main', collect)
    monkeypatch.setattr(runner, 'verify_materialized_assets', verify)
    with pytest.raises(ValueError, match='after-asset failure'):
        runner.execute('torch', 'cpu', output, [OTHER], collect_only=True)
    record = json.loads(output.read_text(encoding='utf-8'))
    assert record['exit_code'] == 1 and record['collected'] == [OTHER]
    assert record['error_type'] == 'ValueError' and record['test_asset_errors']


@pytest.mark.parametrize('change', ['replace', 'resize', 'digest', 'none'])
def test_external_input_is_stable_before_copying_official_tests(tmp_path, monkeypatch, change):
    from contextlib import contextmanager

    destination = tmp_path / 'work'
    destination.mkdir()
    input_path = destination / 'data'
    payload = b'fixture'
    input_path.write_bytes(payload)
    inventory = {
        'data': {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()},
    }
    replacement = tmp_path / 'replacement'
    replacement.write_bytes(payload)
    original = Path.open
    if change == 'replace':

        @contextmanager
        def replace_after_read(path, *args, **kwargs):
            with original(path, *args, **kwargs) as stream:
                yield stream
            replacement.replace(path)

        def open_input(path, *args, **kwargs):
            if path == input_path:
                return replace_after_read(path, *args, **kwargs)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'open', open_input)
    elif change == 'resize':
        inventory['data']['bytes'] += 1
    elif change == 'digest':
        inventory['data']['sha256'] = '0' * 64
    else:
        receipt = assets.materialize_tests(destination, [OTHER], existing_inputs=inventory)
        assert (destination / OTHER).is_file()
        assert input_path.read_bytes() == payload
        assert receipt == assets.verify_materialized_assets(destination, [OTHER])
        return

    message = 'changed during hashing' if change == 'replace' else 'file differs'
    with pytest.raises(ValueError, match=message):
        assets.materialize_tests(destination, [OTHER], existing_inputs=inventory)
    assert sorted(destination.iterdir()) == [input_path]
    assert not (destination / 'tests').exists()
    if change == 'replace':
        assert not replacement.exists()
