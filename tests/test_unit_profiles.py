"""Real host metadata contracts; no SDK/original tests/frameworks are executed."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import runtime_context as runtime
import run_upstream_tests as runner
import unit_profiles as profiles
from _framework_receipts import distribution

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'compatibility.json').read_bytes())
FILES = list(
    json.loads((ROOT / profiles.DECLARATION).read_bytes())['profiles']['modern-processor-only']['files']
)
NAME = 'modern-processor-only'


def measurements():
    from unit_integration import SOURCE, source_inventory

    integration = json.loads((ROOT / profiles.DECLARATION).read_bytes())['profiles'][NAME]['integration']
    return dict(
        source_inventory(integration),
        **{
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (profiles.DECLARATION, profiles.SOURCE, SOURCE)
        },
    )


def test_default_is_an_owned_unchanged_recipe_and_modern_changes_only_declared_versions():
    cfg, binding = profiles.resolve(CONFIG)
    assert cfg == CONFIG and cfg is not CONFIG and binding is None
    modern, binding = profiles.resolve(CONFIG, NAME, FILES, backend="torch")
    assert modern['recipe_versions'] == dict(
        CONFIG['recipe_versions'], transformers='5.15.1', peft='0.19.1', numpy='1.26.4'
    )
    assert modern['_unit_extra_versions'] == {'huggingface-hub': '1.5.0'}
    assert (
        CONFIG['recipe_versions']['transformers'] == '4.56.2'
        and CONFIG['recipe_versions']['trl'] == '0.26.2'
        and CONFIG['recipe_versions']['numpy'] == '1.26.4'
        and modern['recipe_versions']['numpy'] == '1.26.4'
    )
    assert sum(len(v['nodes']) for v in binding['declaration']['files'].values()) == 24


@pytest.mark.parametrize(
    'name,nodes',
    [
        ('unknown', FILES),
        (NAME, [FILES[0] + '::test_text']),
        (NAME, ['tests/utils/test_rewards.py']),
        (NAME, FILES + FILES[:1]),
        (NAME, []),
    ],
)
def test_unknown_subsets_other_files_and_duplicates_are_rejected(name, nodes):
    with pytest.raises(ValueError):
        profiles.resolve(CONFIG, name, nodes, backend="torch")


@pytest.fixture
def modern_installation(tmp_path, monkeypatch):
    config, binding = profiles.resolve(CONFIG, NAME, [FILES[0]], backend="torch")
    versions = dict(config['recipe_versions'], **config['_unit_extra_versions'])
    versions.update(torch='2.7.1')
    paths = {n: distribution(tmp_path / 'site', n, v) for n, v in versions.items()}
    monkeypatch.syspath_prepend(str(tmp_path / 'site'))

    @contextmanager
    def body(backend, device, library, version, cfg, framework_profile, record):
        record['recipe_versions'] = dict(cfg['recipe_versions'])
        yield SimpleNamespace(), None, record

    monkeypatch.setattr(runtime, '_runtime_body', body)
    return SimpleNamespace(config=config, binding=binding, paths=paths, root=tmp_path)


def receipt(item):
    r = dict(
        selected_nodes=[FILES[0]],
        unit_profile=item.binding,
        execution_configuration={'unit_profile': item.binding},
        exit_code=0,
        collected=item.binding['declaration']['files'][FILES[0]]['nodes'],
        measurement_source_sha256=measurements(),
    )
    with runtime.runtime('torch', 'cpu', 'ms-swift', '4.5.2', r, profile=NAME, selected_nodes=[FILES[0]]):
        pass
    return r


def test_native_modern_real_metadata_and_extra_hub_are_required(modern_installation):
    r = receipt(modern_installation)
    assert r['installation_identity_verified'] and runtime.installation_receipt_valid(r)
    assert 'huggingface-hub' in r['installation_identity_required']
    assert r['installation_identity_before']['huggingface-hub']['version'] == '1.5.0'
    assert profiles.verify_record(r) == modern_installation.binding


@pytest.mark.parametrize(
    'name,value',
    [('transformers', '5.15.2'), ('peft', '0.17.1'), ('huggingface-hub', '0.36.2'), ('trl', '0.27.0')],
)
def test_real_installed_version_override_is_rejected_before_framework(modern_installation, name, value):
    p = modern_installation.paths[name] / 'METADATA'
    p.write_text('Name: ' + name + '\nVersion: ' + value + '\n')
    with pytest.raises(RuntimeError, match='recipe versions|profile extra|installation identity'):
        receipt(modern_installation)


@pytest.mark.parametrize(
    'fault',
    ['missing', 'after', 'scope', 'versions', 'extra', 'measurement', 'incomplete-collected', 'config'],
)
def test_success_receipt_cannot_omit_or_resign_scope_and_installation(modern_installation, fault):
    r = receipt(modern_installation)
    if fault == 'missing':
        r.pop('unit_profile')
        r.pop('unit_profile_after')
    elif fault == 'after':
        r['unit_profile_after']['sha256'] = '0' * 64
    elif fault == 'scope':
        r['selected_nodes'] = [FILES[0] + '::test_text']
    elif fault == 'versions':
        r['recipe_versions']['transformers'] = '5.15.2'
    elif fault == 'extra':
        r['installation_identity_before']['huggingface-hub']['version'] = '0.36.2'
    elif fault == 'measurement':
        r['measurement_source_sha256'].pop(profiles.DECLARATION)
    elif fault == 'incomplete-collected':
        r['collected'] = r['collected'][:-1]
    else:
        r['execution_configuration']['unit_profile'] = None
    assert not runtime.installation_receipt_valid(r)
    with pytest.raises(ValueError):
        profiles.verify_record(r)


def test_after_exception_still_reopens_profile_and_installation(modern_installation):
    r = {}
    original = LookupError('original host failure')
    with pytest.raises(LookupError) as captured:
        with runtime.runtime('torch', 'cpu', 'ms-swift', '4.5.2', r, profile=NAME, selected_nodes=[FILES[0]]):
            (modern_installation.paths['huggingface-hub'] / 'RECORD').write_bytes(b'changed')
            raise original
    assert captured.value is original and r['unit_profile_after'] == modern_installation.binding
    assert r['installation_identity_verified'] is False


def test_profile_receipt_tamper_during_body_fails(modern_installation):
    r = {}
    with pytest.raises(RuntimeError, match='profile'):
        with runtime.runtime('torch', 'cpu', 'ms-swift', '4.5.2', r, profile=NAME, selected_nodes=[FILES[0]]):
            r['unit_profile']['sha256'] = '0' * 64
    assert any(x['guard'] == 'unit_profile' for x in r['runtime_guard_errors'])


def test_actual_candidate_requires_dist_conflict_is_rejected_without_framework(modern_installation):
    item = modern_installation
    for n, v in [
        ('jittor', '2.0.2'),
        ('jittor-compat', '2.0.2'),
        (item.config['package'], item.config['version']),
    ]:
        item.paths[n] = distribution(item.root / 'site', n, v)
    p = item.paths[item.config['package']] / 'METADATA'
    with p.open('a') as stream:
        stream.write('Requires-Dist: transformers==4.56.2\nRequires-Dist: peft==0.17.1\n')
    r = {}
    with pytest.raises(ValueError, match='Requires-Dist conflicts'):
        with runtime.runtime(
            'jittor', 'cpu', 'ms-swift', '4.5.2', r, profile=NAME, selected_nodes=[FILES[0]]
        ):
            pytest.fail('conflicting integration cannot reach framework body')
    assert r['unit_profile_dependency_check']['verified'] is False
    assert {x['dependency'] for x in r['unit_profile_dependency_check']['errors']} == {'transformers', 'peft'}


def test_profile_declaration_change_does_not_accept_resigned_hash(tmp_path, monkeypatch):
    root = tmp_path / 'checkout'
    (root / 'support').mkdir(parents=True)
    original = (ROOT / profiles.DECLARATION).read_bytes()
    (root / profiles.DECLARATION).write_bytes(original)
    (root / 'support/results.json').write_text(
        json.dumps({'workflow_tool_sha256': {profiles.DECLARATION: hashlib.sha256(original).hexdigest()}})
    )
    changed = json.loads(original)
    changed['profiles'][NAME]['recipe_versions']['trl'] = '0.27.0'
    (root / profiles.DECLARATION).write_text(json.dumps(changed))
    monkeypatch.setattr(profiles, 'ROOT', root)
    with pytest.raises(ValueError, match='source guard'):
        profiles.resolve(CONFIG, NAME, FILES, backend="torch")


def test_legacy_raw_receipt_keeps_its_original_gate():
    assert profiles.verify_record({'recipe_versions': {'transformers': '4.56.2'}}) is None
    with pytest.raises(ValueError, match='missing bound'):
        profiles.verify_record({'recipe_versions': {'transformers': '5.15.1'}})


@pytest.mark.parametrize(
    'arguments',
    [
        ['--node', FILES[0] + '::test_text'],
        ['--node', 'tests/utils/test_rewards.py'],
        ['--all-official-tests'],
        ['--suite', 'sampler-contracts'],
    ],
)
def test_parent_rejects_wrong_modern_scope_without_worker(tmp_path, monkeypatch, arguments):
    monkeypatch.setattr(
        runner.sys,
        'argv',
        [
            'runner',
            '--backend',
            'torch',
            '--profile',
            NAME,
            *arguments,
            '--output',
            str(tmp_path / 'result.json'),
        ],
    )
    monkeypatch.setattr(runner, 'run_worker', lambda *a, **k: pytest.fail('rejected scope launched a worker'))
    assert runner.main() != 0
    r = json.loads((tmp_path / 'result.json').read_bytes())
    assert r['missing_worker_receipt'] and r['launcher_exit_code'] != 0


def test_formal_auditor_reads_profile_over_complete_host_only_raw_traces(modern_installation, tmp_path):
    from check_unit_evidence import audit_run, EvidenceAuditError
    from test_check_unit_evidence import close_launcher
    from unit_evidence import NodeEvidence
    import shutil

    r = receipt(modern_installation)
    name = FILES[0]
    tests = tmp_path / 'official/tests'
    target = tests.parent / name
    target.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / 'upstream/snapshot' / name, target)
    observer = NodeEvidence(
        SimpleNamespace(Tensor=type('HostFixtureTensor', (), {})), None, 'cpu', tmp_path / 'traces', tests
    )
    reports = []
    for node in r['collected']:
        observer.start(node)
        for phase in ('setup', 'call', 'teardown'):
            observer.record_lifecycle(node, phase, 'passed', None)
            reports.append(dict(nodeid=node, when=phase, outcome='passed', wasxfail=None))
        observer.finish(node)
    r.update(
        kind='official-tests',
        backend='torch',
        device='cpu',
        upstream_commit=CONFIG['upstream_commit'],
        reports=reports,
        node_placement=observer.placements,
        collection_errors=[],
        host_contract_fixture=True,
    )
    close_launcher(r, tmp_path / 'worker.json')
    r['launcher_unit_profile'] = modern_installation.binding
    result = audit_run(r)
    assert (
        result['audit_status'] == 'integrity_verified'
        and result['unit_profile'] == modern_installation.binding
    )
    assert result['device_eligible_node_count'] == 0 and result['device_support_granted'] is False
    # Re-sign a corrupted main+worker receipt: raw hashes alone cannot authorize a removed profile.
    r.pop('worker_receipt')
    r.pop('launcher_exit_code')
    r.pop('worker_reported_exit_code')
    r.pop('launcher_unit_profile')
    r.pop('unit_profile')
    r.pop('unit_profile_after')
    close_launcher(r, tmp_path / 'bad-worker.json')
    with pytest.raises(EvidenceAuditError, match='Unit profile'):
        audit_run(r)


@pytest.mark.parametrize(
    'field,value',
    [
        ('recipe_versions', []),
        ('measurement_source_sha256', []),
        ('execution_configuration', []),
        ('installation_identity_before', []),
        ('installation_identity_required', None),
    ],
)
def test_malformed_profile_proof_is_a_rejection_not_an_observer_crash(modern_installation, field, value):
    r = receipt(modern_installation)
    r[field] = value
    assert runtime.installation_receipt_valid(r) is False
    with pytest.raises(ValueError):
        profiles.verify_record(r)


@pytest.mark.parametrize('missing', [False, True])
def test_launcher_transports_profile_and_rejects_an_unbound_success(
    modern_installation, tmp_path, monkeypatch, missing
):
    from test_official_launcher import configure
    from _installation_receipts import host_installation_receipt
    import asset_access

    def worker(command, output, kwargs):
        options = json.loads(command[-1])
        assert options[9] == NAME and options[3] == [FILES[0]]
        r = host_installation_receipt(tmp_path) if missing else receipt(modern_installation)
        policy = asset_access.policy(environ=kwargs['env'])
        r.update(exit_code=0, asset_access_policy_before=policy, asset_access_policy_after=policy)
        output.write_text(json.dumps(r), encoding='utf-8')
        return SimpleNamespace(returncode=0)

    output = configure(monkeypatch, tmp_path, worker)
    monkeypatch.setattr(
        runner.sys,
        'argv',
        [
            'runner',
            '--backend',
            'torch',
            '--device',
            'cpu',
            '--profile',
            NAME,
            '--node',
            FILES[0],
            '--output',
            str(output),
        ],
    )
    status = runner.main()
    r = json.loads(output.read_bytes())
    assert r['launcher_unit_profile'] == modern_installation.binding
    assert r['worker_reported_exit_code'] == 0
    if missing:
        assert status == r['launcher_exit_code'] == 1 and r['worker_receipt_error']
    else:
        assert status == r['launcher_exit_code'] == 0 and r['unit_profile'] == modern_installation.binding


def test_erased_profile_cannot_hide_behind_a_forged_default_version_summary(modern_installation):
    r = receipt(modern_installation)
    r['unit_profile'] = r['unit_profile_after'] = None
    r['recipe_versions'] = dict(CONFIG['recipe_versions'])
    with pytest.raises(ValueError, match='actual installation'):
        profiles.verify_record(r)
    assert runtime.installation_receipt_valid(r) is False


def test_named_profile_cannot_use_another_official_source_revision(modern_installation):
    r = receipt(modern_installation)
    r['upstream_commit'] = 'a' * 40
    with pytest.raises(ValueError, match='source commit'):
        profiles.verify_record(r)
    assert not runtime.installation_receipt_valid(r)


def test_invalid_requires_dist_does_not_disclose_an_installer_url(modern_installation):
    item = modern_installation
    owner = distribution(item.root / 'site', item.config['package'], item.config['version'])
    with (owner / 'METADATA').open('a') as stream:
        stream.write(
            'Requires-Dist: bad @ https://user:fixture-secret@example.invalid/a extra-invalid-text\n'
        )
    r = {}
    with runtime._installation_guard(item.config, r, (item.config['package'],)):
        with pytest.raises(ValueError, match='invalid candidate dependency metadata') as captured:
            profiles.check_candidate_requirements(item.config, r)
    assert 'fixture-secret' not in str(captured.value) and 'fixture-secret' not in json.dumps(r)
    assert r['unit_profile_dependency_check']['verified'] is False
