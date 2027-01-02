"""Temporary real metadata/RECORD fixtures; no framework or SDK is imported."""
import base64
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tomllib
from types import SimpleNamespace

import pytest

import runtime_context as runtime
import unit_integration as integration
import unit_profiles as profiles
from _framework_receipts import distribution
from test_unit_profiles import CONFIG, FILES, NAME, measurements


ROOT = Path(__file__).resolve().parents[1]


def write_record(site, owner, module):
    files = list(owner.iterdir()) + list((site/module).rglob('*'))
    rows = []
    for path in sorted(set(files)):
        if not path.is_file() or path.name == 'RECORD':
            continue
        data = path.read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        rows.append([path.relative_to(site).as_posix(), 'sha256=' + digest, str(len(data))])
    rows.append([(owner/'RECORD').relative_to(site).as_posix(), '', ''])
    with (owner/'RECORD').open('w', newline='', encoding='utf-8') as stream:
        csv.writer(stream).writerows(rows)


@pytest.fixture
def installed_recipe(tmp_path, monkeypatch):
    config, binding = profiles.resolve(CONFIG, NAME, [FILES[0]], backend="jittor")
    site = tmp_path/'site'
    versions = dict(config['recipe_versions'], **config['_unit_extra_versions'],
                    **{'jittor':'2.0.2', 'jittor-compat':'2.0.2', config['package']:config['version']})
    paths = {name:distribution(site, name, version) for name, version in versions.items()}
    source = ROOT/config['_unit_integration']['source_root']
    project = tomllib.loads((source/'pyproject.toml').read_text(encoding='utf-8'))['project']
    owner = paths[config['package']]
    text = 'Metadata-Version: 2.1\nName: '+config['package']+'\nVersion: '+config['version']+'\n'
    text += ''.join('Requires-Dist: '+value+'\n' for value in project['dependencies'])
    (owner/'METADATA').write_text(text, encoding='utf-8')
    shutil.copytree(source/config['module'], site/config['module'])
    write_record(site, owner, config['module'])
    monkeypatch.syspath_prepend(str(site))
    assert config['module'] not in sys.modules
    bodies = []
    @contextmanager
    def body(backend, device, library, version, cfg, framework_profile, record):
        bodies.append((device, cfg, framework_profile))
        record['recipe_versions'] = dict(cfg['recipe_versions'])
        record['integration_version'] = cfg['version']
        record['runtime_source_sha256'] = dict(record['unit_profile_integration_before']['module_source_sha256'])
        yield SimpleNamespace(), None, record
    monkeypatch.setattr(runtime, '_runtime_body', body)
    item = SimpleNamespace(config=config, binding=binding, site=site, owner=owner, paths=paths, bodies=bodies)
    try:
        yield item
    finally:
        sys.modules.pop(config['module'], None)


def run_candidate(item, body=None):
    record = dict(exit_code=0, execution_configuration={'unit_profile':item.binding},
                  measurement_source_sha256=measurements(), collected=item.binding['declaration']['files'][FILES[0]]['nodes'])
    with runtime.runtime('jittor', 'cpu', 'ms-swift', '4.5.2', record, profile=NAME, selected_nodes=[FILES[0]]):
        if body:
            body(record)
    return record


def test_true_recipe_record_payload_and_inert_module_bind_without_sdk(installed_recipe):
    before = set(sys.modules)
    record = run_candidate(installed_recipe)
    assert record['installation_identity_verified']
    assert record['unit_profile_dependency_check']['owner'] == installed_recipe.config['package']
    assert record['unit_profile_integration_before'] == record['unit_profile_integration_after']
    assert profiles.verify_record(record) == installed_recipe.binding
    assert not {'torch', 'swift', 'jittor', 'torch_npu'} & (set(sys.modules)-before)
    assert installed_recipe.config['module'] in sys.modules


def test_modern_cpu_selector_uses_pinned_ascend_source_profile(installed_recipe):
    run_candidate(installed_recipe)
    device, cfg, profile = installed_recipe.bodies[0]
    relative = 'support/ascend-unit-recipe.json'
    payload = (ROOT/relative).read_bytes()
    declared = json.loads(payload)
    assert device == 'cpu'
    assert cfg['framework_source_commit'] == declared['framework_source_commit']
    assert profile['profile'] == declared
    assert profile['path'] == relative
    assert profile['sha256'] == hashlib.sha256(payload).hexdigest()
    lock_relative = 'support/ascend-unit-public-base-compatibility.json'
    lock_payload = (ROOT/lock_relative).read_bytes()
    lock = json.loads(lock_payload)
    assert profile['public_base_compatibility'] == {
        'lock': lock, 'path': lock_relative, 'sha256': hashlib.sha256(lock_payload).hexdigest()}
    assert declared['framework_source_commit'] == lock['vendor_framework_source_commit']
    assert profile['sha256'] == lock['ascend_unit_recipe_sha256']


@pytest.mark.parametrize('fault', ['payload', 'record-hash', 'metadata-deps', 'legacy-inherited', 'shadow-module'])
def test_wrong_distribution_payload_or_owner_cannot_reach_framework_body(installed_recipe, tmp_path, monkeypatch, fault):
    item = installed_recipe
    if fault == 'payload':
        with (item.site/item.config['module']/'__init__.py').open('a') as stream:
            stream.write('\nchanged = True\n')
    elif fault == 'record-hash':
        path = item.owner/'RECORD'
        path.write_text(path.read_text().replace('sha256=', 'sha256=wrong', 1))
    elif fault == 'metadata-deps':
        path = item.owner/'METADATA'
        path.write_text(path.read_text().replace('huggingface-hub==1.5.0', 'huggingface-hub>=1.5.0'))
        write_record(item.site, item.owner, item.config['module'])
    elif fault == 'legacy-inherited':
        distribution(item.site, CONFIG['package'], CONFIG['version'])
    else:
        shadow = tmp_path / 'shadow' / item.config['module']
        shadow.mkdir(parents=True)
        (shadow/'__init__.py').write_text('__version__ = "0.1.0"\n')
        monkeypatch.syspath_prepend(str(shadow.parent))
    with pytest.raises(ValueError, match='Unit integration'):
        run_candidate(item)
    assert not item.bodies


@pytest.mark.parametrize('fault', ['payload', 'module-version', 'receipt'])
def test_modern_integration_reopens_after_body_and_preserves_failure(installed_recipe, fault):
    item = installed_recipe
    original = LookupError('original unit failure')
    record = {}
    with pytest.raises(LookupError) as captured:
        with runtime.runtime('jittor','cpu','ms-swift','4.5.2',record,profile=NAME,selected_nodes=[FILES[0]]):
            if fault == 'payload':
                with (item.site/item.config['module']/'__init__.py').open('a') as stream:
                    stream.write('\nchanged=True\n')
            elif fault == 'module-version':
                sys.modules[item.config['module']].__version__ = 'wrong'
            else:
                record['unit_profile_integration_before']['version'] = 'wrong'
            raise original
    assert captured.value is original
    assert record['runtime_guard_errors']
    assert not runtime.installation_receipt_valid(record)


def test_record_cannot_resign_changed_actual_module_bytes(installed_recipe):
    item = installed_recipe
    record = run_candidate(item)
    with (item.site/item.config['module']/'__init__.py').open('a') as stream:
        stream.write('\nchanged=True\n')
    write_record(item.site, item.owner, item.config['module'])
    with pytest.raises(ValueError, match='metadata changed|payload differs'):
        profiles.verify_record(record)


@pytest.mark.parametrize('field,value', [('integration_version','wrong'), ('runtime_source_sha256',{})])
def test_main_runtime_identity_cannot_contradict_recipe_proof(installed_recipe,field,value):
    record = run_candidate(installed_recipe)
    record[field] = value
    with pytest.raises(ValueError, match='main integration'):
        profiles.verify_record(record)
    assert not runtime.installation_receipt_valid(record)


def test_old_real_integration_requires_dist_still_conflicts_with_modern_recipe(installed_recipe):
    item = installed_recipe
    owner = distribution(item.site, CONFIG['package'], CONFIG['version'])
    with (owner/'METADATA').open('a') as stream:
        stream.write('Requires-Dist: transformers==4.57.6\nRequires-Dist: peft==0.17.1\n')
    config = dict(item.config, package=CONFIG['package'])
    record = {}
    with runtime._installation_guard(config, record, (CONFIG['package'],)):
        with pytest.raises(ValueError, match='Requires-Dist conflicts'):
            profiles.check_candidate_requirements(config, record)
    assert {item['dependency'] for item in record['unit_profile_dependency_check']['errors']} == {'transformers','peft'}


@pytest.mark.parametrize('root', ['../outside', '/outside', 'recipes/../../outside', 'recipes\\outside', 'C:/outside'])
def test_declared_source_root_cannot_escape_checkout(root):
    config, _ = profiles.resolve(CONFIG, NAME, [FILES[0]], backend="jittor")
    value = dict(config['_unit_integration'], source_root=root)
    with pytest.raises(ValueError, match='contained recipe'):
        integration.source_inventory(value)
