"""External cache/policy host fixtures; no SDK, framework or device execution."""

from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import asset_access as access
import run_upstream_tests as runner
import runtime_context
from _installation_receipts import host_installation_receipt


NODE = 'tests/general/test_data_preprocess.py'


def save(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


def manifest(tmp_path):
    root = tmp_path / 'cache'
    root.mkdir()
    data = root / 'data.arrow'
    data.write_bytes(b'host-only immutable input fixture')
    receipt = tmp_path / 'prepared.json'
    identity = dict(dataset='host-fixture/dataset#20', rows=20, content_sha256='f' * 64)
    save(receipt, dict(status='asset_load_completed', installation_identity_verified=True, **identity))
    path = tmp_path / 'manifest.json'
    value = dict(
        schema_version=1,
        cache_roots=[str(root)],
        immutable_files=[dict(root=0, path=data.name, bytes=data.stat().st_size, sha256=access._sha(data))],
        input_receipts=[dict(path=str(receipt), sha256=access._sha(receipt), **identity)],
    )
    save(path, value)
    return path, value, root, data, receipt


def test_default_and_opt_in_set_all_four_flags_and_redact_endpoints():
    for allow in (False, True):
        env = access.offline_environment(allow)
        env['HF_ENDPOINT'] = 'https://name:secret@example.org/endpoint?token=private#fragment'
        policy = access.policy(allow, '/external/manifest.json' if allow else None, env)
        assert access.valid_policy(policy)
        assert policy['endpoints']['huggingface']['endpoint'] == 'https://example.org/endpoint'
        assert 'secret' not in json.dumps(policy) and 'private' not in json.dumps(policy)
        assert set(policy['offline_flags'].values()) == {'0' if allow else '1'}
        assert policy['device_support_granted'] is False


@pytest.mark.parametrize('allow,path', [(True, None), (False, 'manifest.json')])
def test_network_and_manifest_must_be_explicit_together(allow, path):
    with pytest.raises(ValueError, match='requires'):
        access.policy(allow, path, {})


def test_real_cache_inventory_preserves_added_modified_and_removed_facts(tmp_path):
    path, _, root, _, _ = manifest(tmp_path)
    mutable = root / 'metadata.json'
    mutable.write_text('before')
    removed = root / 'old'
    removed.write_text('old')
    before = access.snapshot(path)
    assert before['verified']
    mutable.write_text('after')
    removed.unlink()
    (root / 'new').write_text('new')
    after = access.snapshot(path, before)
    assert after['verified']
    assert after['changes'] == dict(added=['0/new'], modified=['0/metadata.json'], removed=['0/old'])
    assert after['remote_content_immutability_proven'] is False


@pytest.mark.parametrize('fault', ['bytes', 'missing', 'receipt', 'manifest', 'traversal', 'bool-root'])
def test_identity_failures_return_failed_after_facts(tmp_path, fault):
    path, value, root, data, receipt = manifest(tmp_path)
    before = access.snapshot(path)
    assert before['verified']
    if fault == 'bytes':
        data.write_bytes(b'changed')
    elif fault == 'missing':
        data.unlink()
    elif fault == 'receipt':
        receipt.write_text('{}')
    elif fault == 'manifest':
        value['extra'] = 'changed'
        save(path, value)
    elif fault == 'traversal':
        value['immutable_files'][0]['path'] = '../outside'
        save(path, value)
    else:
        value['immutable_files'][0]['root'] = True
        save(path, value)
    after = access.snapshot(path, before)
    assert after['verified'] is False and after['errors']
    assert 'changes' in after and after['remote_content_immutability_proven'] is False


def test_symlink_outside_cache_is_rejected_even_with_matching_data(tmp_path):
    path, _, root, data, _ = manifest(tmp_path)
    outside = tmp_path / 'outside'
    outside.write_bytes(data.read_bytes())
    data.unlink()
    try:
        data.symlink_to(outside)
    except OSError as error:
        pytest.skip('Symlink creation unavailable: ' + str(error))
    assert not access.snapshot(path)['verified']


def test_manifest_must_remain_external(tmp_path, monkeypatch):
    path, _, _, _, _ = manifest(tmp_path)
    monkeypatch.setattr(access, 'ROOT', tmp_path)
    assert not access.snapshot(path)['verified']


def test_manifest_switch_during_read_is_rejected(tmp_path, monkeypatch):
    path, _, _, _, _ = manifest(tmp_path)
    original = Path.read_bytes

    def switched(candidate):
        payload = original(candidate)
        if candidate == path:
            candidate.write_bytes(payload + b' ')
        return payload

    monkeypatch.setattr(Path, 'read_bytes', switched)
    result = access.snapshot(path)
    assert not result['verified']
    assert 'changed during reading' in result['errors'][0]['error']


def test_parent_passes_explicit_selection_and_actual_policy_to_worker(tmp_path, monkeypatch):
    path, _, root, _, _ = manifest(tmp_path)
    output = tmp_path / 'output.json'
    monkeypatch.setattr(
        runner.sys,
        'argv',
        [
            'runner',
            '--backend',
            'torch',
            '--device',
            'cpu',
            '--node',
            NODE,
            '--allow-network-assets',
            '--asset-manifest',
            str(path),
            '--output',
            str(output),
        ],
    )

    def worker(command, **kwargs):
        options = json.loads(command[-1])
        arguments = inspect.signature(runner.execute).bind(*options).arguments
        assert arguments['allow_network_assets'] is True
        assert arguments['asset_manifest'] == str(path.resolve())
        assert all(kwargs['env'][name] == '0' for name in access.OFFLINE_FLAGS)
        policy = access.policy(True, path, kwargs['env'])
        before = access.snapshot(path)
        (root / 'downloaded-metadata.json').write_text('live metadata fixture')
        receipt = host_installation_receipt(tmp_path)
        receipt.update(
            exit_code=0,
            asset_access_policy_before=policy,
            asset_access_policy_after=policy,
            network_assets_before=before,
            network_assets_after=access.snapshot(path, before),
        )
        save(Path(options[2]), receipt)
        return dict(
            returncode=0,
            worker_process_exit_code=0,
            error=None,
            error_type=None,
            process_control={'closed': True},
        )

    monkeypatch.setattr(runner, 'run_worker', worker)
    assert runner.main() == 0
    result = json.loads(output.read_text())
    assert result['launcher_asset_access_policy']['allow_network_assets']
    assert result['launcher_network_assets']['after']['changes']['added'] == ['0/downloaded-metadata.json']
    assert result['network_assets_after']['remote_content_immutability_proven'] is False


def test_success_without_any_input_policy_proof_is_rejected(tmp_path, monkeypatch):
    from test_official_launcher import configure

    def worker(command, output, kwargs):
        receipt = host_installation_receipt(tmp_path)
        del receipt['asset_access_policy_before'], receipt['asset_access_policy_after']
        save(output, dict(receipt, exit_code=0))
        return SimpleNamespace(returncode=0)

    output = configure(monkeypatch, tmp_path, worker)
    assert runner.main() == 1
    record = json.loads(output.read_text())
    assert record['worker_reported_exit_code'] == 0
    assert 'input access policy' in record['worker_receipt_error']


@pytest.mark.parametrize('failure', ['timeout', 'exception'])
def test_parent_failure_still_records_after_input_inventory(tmp_path, monkeypatch, failure):
    path, _, root, _, _ = manifest(tmp_path)
    output = tmp_path / 'output.json'
    monkeypatch.setattr(
        runner.sys,
        'argv',
        [
            'runner',
            '--backend',
            'torch',
            '--node',
            NODE,
            '--allow-network-assets',
            '--asset-manifest',
            str(path),
            '--output',
            str(output),
        ],
    )

    def worker(command, **kwargs):
        (root / 'new').write_text('created before failure')
        if failure == 'timeout':
            raise runner.subprocess.TimeoutExpired(command, kwargs['timeout'])
        raise OSError('original worker launch failure')

    monkeypatch.setattr(runner, 'run_worker', worker)
    assert runner.main() != 0
    record = json.loads(output.read_text())
    assert record['launcher_network_assets']['after']['verified']
    assert record['launcher_network_assets']['after']['changes']['added'] == ['0/new']
    assert record['launcher_error_type'] == ('TimeoutExpired' if failure == 'timeout' else 'OSError')


@pytest.mark.parametrize('body_fails', [False, True])
def test_worker_after_guard_rejects_changed_input_and_preserves_pytest_or_error(
    tmp_path, monkeypatch, body_fails
):
    path, _, _, data, _ = manifest(tmp_path)
    output = tmp_path / 'worker.json'

    @contextmanager
    def runtime(*args):
        try:
            yield SimpleNamespace(Tensor=type('Tensor', (), {})), None, {}
        finally:
            data.write_bytes(b'changed after nominal tests')

    def collect(arguments, plugins):
        if body_fails:
            raise RuntimeError('original pytest failure')
        plugins[0].pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid=NODE)]))
        return 0

    monkeypatch.setattr(runtime_context, 'runtime', runtime)
    monkeypatch.setattr(pytest, 'main', collect)
    flags = {key: os.environ.get(key) for key in access.OFFLINE_FLAGS}
    with pytest.raises((RuntimeError, ValueError), match='original pytest failure|Input access policy'):
        runner.execute(
            'torch', 'cpu', output, [NODE], collect_only=True, allow_network_assets=True, asset_manifest=path
        )
    record = json.loads(output.read_text())
    assert record['exit_code'] == 1 and record['network_assets_after']['verified'] is False
    assert record['network_assets_after']['changes']['modified'] == ['0/data.arrow']
    assert record['network_asset_errors']
    if body_fails:
        assert record['error'] == 'original pytest failure'
    else:
        assert record['pytest_exit_code'] == 0
    assert {key: os.environ.get(key) for key in access.OFFLINE_FLAGS} == flags
    assert record['measurement_source_sha256']['tools/asset_access.py'] == access._sha(Path(access.__file__))


def test_child_cannot_substitute_another_manifest_identity(tmp_path):
    path, _, _, _, _ = manifest(tmp_path)
    policy = access.policy(True, path, access.offline_environment(True))
    before = access.snapshot(path)
    record = dict(
        asset_access_policy_before=policy,
        asset_access_policy_after=policy,
        network_assets_before=dict(before, manifest_sha256='0' * 64),
        network_assets_after=dict(before, manifest_sha256='0' * 64),
    )
    assert access.receipt_valid(record, policy, before) is False
