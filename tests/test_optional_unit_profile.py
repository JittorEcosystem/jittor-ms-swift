"""Real host metadata and trace fixtures, never optional SDKs or devices."""

import builtins
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest
import run_upstream_tests as runner
import runtime_context as runtime
import unit_integration as integration
import unit_profiles as profiles
from _framework_receipts import distribution

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'compatibility.json').read_bytes())
NAME = 'optional-native-megatron-ray'
DECLARATION = json.loads((ROOT / profiles.DECLARATION).read_bytes())['profiles'][NAME]
FILES = list(DECLARATION['files'])


def resolved():
    return profiles.resolve(CONFIG, NAME, FILES, backend='torch')


@pytest.fixture
def native_installation(tmp_path, monkeypatch):
    config, binding = resolved()
    versions = dict(config['recipe_versions'], **config['_unit_extra_versions'])
    paths = {n: distribution(tmp_path / 'site', n, v) for n, v in versions.items()}
    monkeypatch.syspath_prepend(str(tmp_path / 'site'))

    @contextmanager
    def body(backend, device, library, version, cfg, framework_profile, record):
        record['recipe_versions'] = dict(cfg['recipe_versions'])
        yield SimpleNamespace(Tensor=type('HostFixtureTensor', (), {})), None, record

    monkeypatch.setattr(runtime, '_runtime_body', body)
    return SimpleNamespace(config=config, binding=binding, paths=paths)


def receipt(item):
    r = dict(
        exit_code=0,
        selected_nodes=FILES,
        execution_configuration={'unit_profile': item.binding},
        collected=[n for file in FILES for n in item.binding['declaration']['files'][file]['nodes']],
        measurement_source_sha256=runner.measurement_sources(item.binding),
    )
    with runtime.runtime('torch', 'cpu', 'ms-swift', '4.5.2', r, profile=NAME, selected_nodes=FILES):
        pass
    return r


def test_exact_optional_recipe_is_native_without_a_recipe_distribution(native_installation, monkeypatch):
    item = native_installation
    assert item.config['recipe_versions'] == dict(
        CONFIG['recipe_versions'], transformers='4.57.6', numpy='1.26.0'
    )
    assert item.config['package'] == CONFIG['package'] and item.config['_unit_integration'] is None
    assert item.binding['integration_source_sha256'] == {}
    assert item.binding['declaration']['allowed_backends'] == ['torch']
    assert [len(item.binding['declaration']['files'][f]['nodes']) for f in FILES] == [4, 16]
    assert item.config['recipe_versions']['trl'] == '0.26.2'

    def forbidden(*a, **k):
        pytest.fail('Native null selection used candidate integration')

    for name in ('source_inventory', 'capture', 'bind_import'):
        monkeypatch.setattr(integration, name, forbidden)
    r = receipt(item)
    assert runtime.installation_receipt_valid(r) and profiles.verify_record(r) == item.binding
    assert r['installation_identity_before'][CONFIG['package']] is None
    assert set(item.config['_unit_extra_versions']) <= set(r['installation_identity_required'])
    assert r['measurement_source_sha256'][integration.SOURCE]
    assert not any(n.startswith('recipes/') for n in r['measurement_source_sha256'])


@pytest.mark.parametrize('backend', [None, 'jittor', 'unknown'])
def test_named_backend_is_mandatory_and_checked_before_runtime_or_integration(monkeypatch, backend):
    def forbidden(*a, **k):
        pytest.fail('backend refusal reached installation/framework/integration')

    monkeypatch.setattr(runtime, '_installation_guard', forbidden)
    monkeypatch.setattr(runtime, '_runtime_body', forbidden)
    monkeypatch.setattr(integration, 'validate_declaration', forbidden)
    with pytest.raises(ValueError, match='backend'):
        profiles.resolve(CONFIG, NAME, FILES, backend=backend)
    with pytest.raises(ValueError, match='backend'):
        with runtime.runtime(backend, 'cpu', 'ms-swift', '4.5.2', profile=NAME, selected_nodes=FILES):
            pytest.fail('disallowed runtime yielded')


@pytest.mark.parametrize('collect_only', [False, True])
def test_launcher_refuses_candidate_without_spawning_or_framework_import(tmp_path, monkeypatch, collect_only):
    output = tmp_path / 'refused.json'
    arguments = [
        'runner',
        '--backend',
        'jittor',
        '--device',
        'ascend',
        '--profile',
        NAME,
        '--node',
        FILES[0],
        '--output',
        str(output),
    ]
    if collect_only:
        arguments.append('--collect-only')
    monkeypatch.setattr(runner.sys, 'argv', arguments)
    monkeypatch.setattr(runner, 'run_worker', lambda *a, **k: pytest.fail('candidate was spawned'))
    original = builtins.__import__

    def guarded(name, *a, **k):
        assert name.split('.')[0] not in {'torch', 'torch_npu', 'jittor', 'swift'}
        return original(name, *a, **k)

    with monkeypatch.context() as scoped:
        scoped.setattr(builtins, '__import__', guarded)
        assert runner.main() != 0
    r = json.loads(output.read_bytes())
    assert r['requested_unit_profile'] == NAME and r['missing_worker_receipt']
    assert r['launcher_error_type'] == 'ValueError' and r['launcher_exit_code'] != 0


def test_direct_worker_refuses_candidate_and_still_publishes_failure_json(tmp_path, monkeypatch):
    output = tmp_path / 'worker.json'
    original = builtins.__import__

    def guarded(name, *a, **k):
        assert name.split('.')[0] not in {'torch', 'torch_npu', 'jittor', 'swift', 'numpy'}
        return original(name, *a, **k)

    with monkeypatch.context() as scoped:
        scoped.setattr(builtins, '__import__', guarded)
        with pytest.raises(ValueError, match='backend'):
            runner.execute('jittor', 'cpu', output, FILES, profile=NAME)
    r = json.loads(output.read_bytes())
    assert r['error_type'] == 'ValueError' and r['exit_code'] == 1
    assert r['backend'] == 'jittor' and r['requested_unit_profile'] == NAME
    assert r['measurement_source_sha256']


@pytest.mark.parametrize(
    'fault', ['backend', 'forged-integration', 'node-subset', 'omitted-method', 'erased', 'forged-default']
)
def test_scope_backend_or_erased_selector_cannot_authorize_a_receipt(native_installation, fault):
    r = receipt(native_installation)
    if fault == 'backend':
        r['backend'] = 'jittor'
    elif fault == 'forged-integration':
        r['unit_profile_integration_before'] = {'verified': True}
    elif fault == 'node-subset':
        r['selected_nodes'] = [r['collected'][0]]
    elif fault == 'omitted-method':
        r['collected'] = r['collected'][1:]
    else:
        for key in ('unit_profile', 'unit_profile_after', 'launcher_unit_profile'):
            r.pop(key, None)
        r['measurement_source_sha256'].pop(profiles.SOURCE)
        if fault == 'forged-default':
            r['recipe_versions'] = dict(CONFIG['recipe_versions'])
    with pytest.raises(ValueError):
        profiles.verify_record(r)
    assert not runtime.installation_receipt_valid(r)


@pytest.mark.parametrize(
    'name,value', [('numpy', '1.26.4'), ('huggingface-hub', '1.5.0'), ('mindspeed', '0.17.0')]
)
def test_actual_extra_or_numpy_versions_cannot_be_overridden(native_installation, name, value):
    (native_installation.paths[name] / 'METADATA').write_text('Name: ' + name + '\nVersion: ' + value + '\n')
    with pytest.raises(RuntimeError, match='recipe versions|extra versions'):
        receipt(native_installation)


def test_same_version_extra_record_change_preserves_primary_exception(native_installation):
    original = LookupError('real host body sentinel')
    r = {}
    with pytest.raises(LookupError) as caught:
        with runtime.runtime('torch', 'cpu', 'ms-swift', '4.5.2', r, profile=NAME, selected_nodes=FILES):
            (native_installation.paths['mindspeed'] / 'RECORD').write_bytes(b'changed same-version record')
            raise original
    assert caught.value is original and r['installation_identity_verified'] is False
    assert r['unit_profile_after'] == native_installation.binding


@pytest.mark.parametrize('measurement_failure', [False, True])
def test_null_worker_finally_publishes_original_exception_and_measurement_facts(
    native_installation, tmp_path, monkeypatch, measurement_failure
):
    from test_materializer import materialize_tests

    sandbox = tmp_path / 'official'
    materialize_tests(sandbox, FILES)
    monkeypatch.chdir(sandbox)
    monkeypatch.setitem(sys.modules, 'numpy', SimpleNamespace())
    original = LookupError('original pytest body sentinel')

    def fake_pytest(*a, **k):
        raise original  # no original test or collection is executed

    monkeypatch.setattr(pytest, 'main', fake_pytest)
    if measurement_failure:

        def failed(*a):
            raise OSError('measurement closing sentinel')

        monkeypatch.setattr(runner, 'measurement_sources', failed)
    output = tmp_path / 'failure.json'
    with pytest.raises(LookupError) as caught:
        runner.execute('torch', 'cpu', output, FILES, profile=NAME)
    assert caught.value is original
    r = json.loads(output.read_bytes())
    assert r['error_type'] == 'LookupError' and r['error'] == str(original) and r['exit_code'] == 1
    assert r['installation_identity_verified'] and r['unit_profile_after'] == native_installation.binding
    assert bool(r.get('measurement_source_errors')) == measurement_failure
    if not measurement_failure:
        assert r['measurement_source_sha256'][integration.SOURCE]


def test_auditor_binds_native_null_over_complete_real_host_only_raw_traces(native_installation, tmp_path):
    from check_unit_evidence import audit_run, EvidenceAuditError
    from test_check_unit_evidence import close_launcher
    from unit_evidence import NodeEvidence

    r = receipt(native_installation)
    root = tmp_path / 'official'
    for file in FILES:
        target = root / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'upstream/snapshot' / file, target)
    observer = NodeEvidence(
        SimpleNamespace(Tensor=type('HostFixtureTensor', (), {})),
        None,
        'cpu',
        tmp_path / 'traces',
        root / 'tests',
    )
    reports = []
    for node in reversed(r['collected']):  # actual unittest order need not be declaration order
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
    r['launcher_unit_profile'] = native_installation.binding
    result = audit_run(r)
    assert result['audit_status'] == 'integrity_verified' and result['device_eligible_node_count'] == 0
    assert result['device_support_granted'] is False
    r['backend'] = 'jittor'
    with pytest.raises(EvidenceAuditError, match='backend'):
        audit_run(r)


def test_native_launcher_transports_full_scope_and_validates_real_metadata(
    native_installation, tmp_path, monkeypatch
):
    from test_official_launcher import configure
    import asset_access

    def worker(command, output, kwargs):
        options = json.loads(command[-1])
        arguments = inspect.signature(runner.execute).bind(*options).arguments
        assert arguments['backend'] == 'torch' and arguments['nodes'] == FILES
        assert arguments['profile'] == NAME
        r = receipt(native_installation)
        policy = asset_access.policy(environ=kwargs['env'])
        r.update(
            host_contract_fixture=True, asset_access_policy_before=policy, asset_access_policy_after=policy
        )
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
            '--node',
            FILES[1],
            '--output',
            str(output),
        ],
    )
    assert runner.main() == 0
    r = json.loads(output.read_bytes())
    assert r['launcher_unit_profile'] == native_installation.binding
    assert r['installation_identity_verified'] and len(r['collected']) == 20


def test_measurement_error_retains_failed_pytest_status_and_closes_json(
    native_installation, tmp_path, monkeypatch
):
    from test_materializer import materialize_tests

    sandbox = tmp_path / 'official'
    materialize_tests(sandbox, FILES)
    monkeypatch.chdir(sandbox)
    monkeypatch.setitem(sys.modules, 'numpy', SimpleNamespace())
    monkeypatch.setattr(pytest, 'main', lambda *a, **k: 1)  # no collection or original test execution

    def failed(*a):
        raise OSError('measurement failure after pytest failed')

    monkeypatch.setattr(runner, 'measurement_sources', failed)
    output = tmp_path / 'failure.json'
    with pytest.raises(OSError, match='measurement failure'):
        runner.execute('torch', 'cpu', output, FILES, profile=NAME)
    r = json.loads(output.read_bytes())
    assert r['exit_code'] == r['pytest_exit_code'] == 1
    assert r['measurement_source_errors'] and r['error_type'] == 'OSError'


@pytest.mark.parametrize(
    'fault',
    [
        'no-backends',
        'duplicates',
        'candidate-null',
        'overlap',
        'canonical-name',
        'version-range',
        'missing-method',
        'wrong-sha',
    ],
)
def test_source_guarded_but_invalid_declarations_are_rejected(tmp_path, monkeypatch, fault):
    root = tmp_path / 'checkout'
    (root / 'support').mkdir(parents=True)
    (root / 'tools').mkdir()
    raw = json.loads((ROOT / profiles.DECLARATION).read_bytes())
    p = raw['profiles'][NAME]
    if fault == 'no-backends':
        p['allowed_backends'] = []
    elif fault == 'duplicates':
        p['allowed_backends'] = ['torch', 'torch']
    elif fault == 'candidate-null':
        p['allowed_backends'] = ['torch', 'jittor']
    elif fault == 'overlap':
        p['extra_versions']['numpy'] = '1.26.0'
    elif fault == 'canonical-name':
        p['extra_versions']['huggingface_hub'] = p['extra_versions'].pop('huggingface-hub')
    elif fault == 'version-range':
        p['extra_versions']['mindspeed'] = '>=0.16.0'
    elif fault == 'missing-method':
        p['files'][FILES[0]]['nodes'].pop()
    else:
        p['files'][FILES[0]]['sha256'] = '0' * 64
    (root / profiles.DECLARATION).write_text(json.dumps(raw), encoding='utf-8')
    shutil.copyfile(ROOT / profiles.SOURCE, root / profiles.SOURCE)
    (root / 'upstream').mkdir()
    shutil.copyfile(ROOT / 'upstream/lock.json', root / 'upstream/lock.json')
    for file in FILES:
        target = root / 'upstream/snapshot' / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'upstream/snapshot' / file, target)
    (root / 'support/results.json').write_text(
        json.dumps(
            {
                'workflow_tool_sha256': {
                    name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                    for name in (profiles.DECLARATION, profiles.SOURCE)
                }
            }
        )
    )
    monkeypatch.setattr(profiles, 'ROOT', root)
    with pytest.raises(ValueError):
        resolved()


@pytest.mark.parametrize(
    'source',
    [
        b'@parametrize("x", [1])\ndef test_x(x): pass',
        b'class TestChild(UnknownBase):\n def test_x(self): pass',
    ],
)
def test_unreviewed_parameterized_or_inherited_collection_is_not_guessed(source):
    with pytest.raises(ValueError, match='unsupported'):
        profiles._static_nodes('tests/fixture.py', source)
