"""Host contracts for manifest-bound relative inputs in official pytest CWD."""

from contextlib import contextmanager
import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import asset_access as access
import run_upstream_tests as runner
import runtime_context
import test_materializer
from _installation_receipts import host_installation_receipt

NODE = 'tests/general/test_data_preprocess.py'
RAY_NODE = 'tests/megatron/test_ray_gkd.py'
RAY_ASSET = 'examples/ray/gkd/rollout_colocate_teacher_colocate.yaml'


def prepared_project(tmp_path):
    root = tmp_path / 'project'
    fixture = root / 'Qwen' / 'Qwen2___5-Math-1___5B-Instruct' / 'config.json'
    fixture.parent.mkdir(parents=True)
    fixture.write_text('{"model_type":"host-fixture"}\n', encoding='utf-8')
    data = root / 'input.bin'
    data.write_bytes(b'other declared project input')
    identity = dict(dataset='fixture/input', rows=1, content_sha256='a' * 64)
    receipt = tmp_path / 'prepared.json'
    receipt.write_text(
        json.dumps(dict(status='asset_load_completed', installation_identity_verified=True, **identity))
    )
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(
        json.dumps(
            dict(
                schema_version=1,
                cache_roots=[str(root)],
                immutable_files=[
                    dict(
                        root=0,
                        path=path.relative_to(root).as_posix(),
                        bytes=path.stat().st_size,
                        sha256=access._sha(path),
                    )
                    for path in (fixture, data)
                ],
                input_receipts=[dict(path=str(receipt), sha256=access._sha(receipt), **identity)],
            )
        )
    )
    return manifest, root, fixture


def test_explicit_working_directory_is_the_worker_cwd_and_keeps_inputs(tmp_path, monkeypatch):
    manifest, root, fixture = prepared_project(tmp_path)
    output = tmp_path / 'parent.json'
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
            RAY_NODE,
            '--allow-network-assets',
            '--asset-manifest',
            str(manifest),
            '--working-directory',
            str(root),
            '--output',
            str(output),
        ],
    )

    def worker(command, **kwargs):
        options = json.loads(command[-1])
        arguments = inspect.signature(runner.execute).bind(*options).arguments
        inputs = arguments['working_directory_inputs']
        cwd = Path(kwargs['cwd'])
        assert cwd == root and (cwd / fixture.relative_to(root)).read_bytes() == fixture.read_bytes()
        assert (cwd / RAY_NODE).is_file() and (cwd / 'pytest.ini').is_file()
        assert (cwd / RAY_ASSET).is_file()
        before = access.snapshot(manifest)
        policy = access.policy(True, manifest, kwargs['env'])
        wd = dict(inputs, before=inputs, after=inputs)
        raw = host_installation_receipt(tmp_path)
        raw.update(
            exit_code=0,
            asset_access_policy_before=policy,
            asset_access_policy_after=policy,
            network_assets_before=before,
            network_assets_after=access.snapshot(manifest, before),
            working_directory=wd,
        )
        Path(options[2]).write_text(json.dumps(raw), encoding='utf-8')
        return dict(
            returncode=0,
            worker_process_exit_code=0,
            error=None,
            error_type=None,
            process_control={'closed': True},
        )

    monkeypatch.setattr(runner, 'run_worker', worker)
    assert runner.main() == 0
    record = json.loads(output.read_text(encoding='utf-8'))
    assert record['launcher_working_directory']['path'] == str(root.resolve())
    assert record['working_directory']['path'] == str(root.resolve())
    assert record['audited_working_directory']['file_count'] == 2
    assert record['launcher_working_directory']['before'] == record['launcher_working_directory']['after']
    assert RAY_ASSET in record['test_materialization']['before']['copied_assets_sha256']


def test_pytest_call_sees_manifest_bound_relative_input_from_actual_cwd(tmp_path, monkeypatch):
    manifest, root, fixture = prepared_project(tmp_path)
    inputs = access.working_directory_inventory(root, access.snapshot(manifest))
    test_materializer.materialize_tests(root, [NODE], existing_inputs=inputs['files'])
    seen = {}

    @contextmanager
    def runtime(*args, **kwargs):
        yield SimpleNamespace(Tensor=type('Tensor', (), {})), None, {}

    def pytest_main(arguments, plugins):
        seen['cwd'] = Path.cwd().resolve()
        seen['input'] = (Path.cwd() / fixture.relative_to(root)).read_bytes()
        plugins[0].pytest_collection_finish(
            SimpleNamespace(items=[SimpleNamespace(nodeid=NODE + '::test_host')])
        )
        return 0

    monkeypatch.setattr(runtime_context, 'runtime', runtime)
    monkeypatch.setattr(
        runner.pytest if hasattr(runner, 'pytest') else __import__('pytest'), 'main', pytest_main
    )
    monkeypatch.chdir(root)
    output = tmp_path / 'worker.json'
    assert (
        runner.execute(
            'torch',
            'cpu',
            output,
            [NODE],
            collect_only=True,
            allow_network_assets=True,
            asset_manifest=manifest,
            working_directory_inputs=inputs,
        )
        == 0
    )
    assert seen == {'cwd': root.resolve(), 'input': fixture.read_bytes()}
    raw = json.loads(output.read_text(encoding='utf-8'))
    assert raw['working_directory']['before'] == raw['working_directory']['after']


def test_default_runner_still_uses_an_isolated_temporary_directory(tmp_path, monkeypatch):
    manifest, _, _ = prepared_project(tmp_path)
    output = tmp_path / 'parent.json'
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
            str(manifest),
            '--output',
            str(output),
        ],
    )

    def worker(command, **kwargs):
        assert Path(kwargs['cwd']).name.startswith('swift-official-')
        return dict(
            returncode=1,
            worker_process_exit_code=1,
            error=None,
            error_type=None,
            process_control={'closed': True},
        )

    monkeypatch.setattr(runner, 'run_worker', worker)
    assert runner.main() != 0
    assert 'launcher_working_directory' not in json.loads(output.read_text(encoding='utf-8'))


def test_working_directory_requires_live_manifest_and_rejects_symlinks(tmp_path, monkeypatch):
    manifest, root, _ = prepared_project(tmp_path)
    output = tmp_path / 'offline.json'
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
            '--working-directory',
            str(root),
            '--output',
            str(output),
        ],
    )
    assert runner.main() != 0
    assert 'requires --allow-network-assets' in json.loads(output.read_text())['launcher_error']
    alias = tmp_path / 'project-alias'
    try:
        alias.symlink_to(root, target_is_directory=True)
    except OSError as error:
        pytest.skip('Symlink creation unavailable: ' + str(error))
    with pytest.raises(ValueError, match='symlink'):
        access.working_directory_inventory(alias, access.snapshot(manifest))


def test_unbound_files_and_materialization_collisions_are_rejected(tmp_path):
    manifest, root, _ = prepared_project(tmp_path)
    (root / 'unbound.txt').write_text('unbound', encoding='utf-8')
    with pytest.raises(ValueError, match='immutable in its manifest'):
        access.working_directory_inventory(root, access.snapshot(manifest))
    collision = tmp_path / 'collision'
    collision.mkdir()
    config = collision / 'pytest.ini'
    config.write_text('keep original')
    inventory = {'pytest.ini': {'bytes': config.stat().st_size, 'sha256': access._sha(config)}}
    with pytest.raises(ValueError, match='conflicts'):
        test_materializer.materialize_tests(collision, [NODE], existing_inputs=inventory)
    assert config.read_text() == 'keep original'


def test_raw_auditor_binds_receipt_and_rejects_hash_tampering(tmp_path):
    from check_unit_evidence import EvidenceAuditError, audit_run
    from test_check_unit_evidence import close_launcher, evidence

    run, expected, _ = evidence(tmp_path, closed=False)
    manifest, root, _ = prepared_project(tmp_path)
    before = access.snapshot(manifest)
    inputs = access.working_directory_inventory(root, before)
    policy = access.policy(True, manifest, access.offline_environment(True))
    working = dict(inputs, before=inputs, after=inputs)
    run.update(
        asset_access_policy_before=policy,
        asset_access_policy_after=policy,
        network_assets_before=before,
        network_assets_after=before,
        launcher_asset_access_policy=policy,
        launcher_network_assets={'before': before, 'after': before},
        launcher_working_directory=working,
        working_directory=working,
    )
    close_launcher(run, tmp_path / 'worker.json')
    assert audit_run(run, expected)['input_working_directory']['file_count'] == 2
    tampered = copy.deepcopy(run)
    tampered['working_directory']['after']['files']['input.bin']['sha256'] = 'f' * 64
    close_launcher(tampered, tmp_path / 'worker-tampered.json')
    with pytest.raises(EvidenceAuditError, match='working-directory'):
        audit_run(tampered, expected)
    tampered = copy.deepcopy(run)
    tampered['working_directory']['before']['path'] = str(root / 'other')
    tampered['working_directory']['after']['path'] = str(root / 'other')
    close_launcher(tampered, tmp_path / 'worker-cwd-tampered.json')
    with pytest.raises(EvidenceAuditError, match='before identity'):
        audit_run(tampered, expected)
