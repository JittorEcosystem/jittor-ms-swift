"""Host file/provenance contracts only; no SDK, model or device acceptance."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

import argument_inputs as inputs

FILE = 'tests/megatron/test_megatron_args.py'
PROFILE = {'name': 'optional-native-megatron-ray'}


def save(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def untrusted_manifest(tmp_path, monkeypatch):
    """A deliberately unsuccessful producer, for public-entry rejection tests."""
    profile = copy.deepcopy(
        json.loads(inputs.PROFILE_LOCK.read_bytes())['profiles']['megatron-argument-state-7882-v1']
    )
    references = {}
    files = {}
    for name in inputs._ARTIFACTS:
        path = tmp_path / (name + '.json')
        path.write_bytes(b'{}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        profile['artifacts_sha256'][name] = digest
        references[name] = {'path': str(path), 'sha256': digest}
        files[name] = path
    monkeypatch.setattr(inputs, '_profile', lambda name: (profile, 'a' * 64))
    manifest = {
        'schema_version': 1,
        'kind': inputs.KIND,
        'profile_id': 'host-untrusted',
        'artifacts': references,
    }
    path = tmp_path / 'manifest.json'
    save(path, manifest)
    return path, manifest, profile, files


def test_profile_is_argument_state_with_real_producer_not_weights():
    profile = json.loads(inputs.PROFILE_LOCK.read_bytes())['profiles']['megatron-argument-state-7882-v1']
    assert profile['job'] == 7882 and len(profile['artifacts_sha256']) == 15
    assert profile['is_weights_checkpoint'] is False
    assert profile['allowed_backends'] == ['torch'] and profile['allowed_devices'] == ['ascend']
    assert profile['consumer_file'] == FILE and profile['copied_files'] == ['args.json']
    assert profile['argument_file']['bytes'] == 37856
    assert sum(item['bytes'] for item in profile['config_payloads'].values()) == 906
    assert profile['installation_versions']['trl'] == '0.26.2'
    assert '/home/' not in json.dumps(profile)


@pytest.mark.parametrize('name', sorted(inputs._ARTIFACTS))
def test_resigning_manifest_cannot_replace_any_reviewed_producer_artifact(untrusted_manifest, name):
    path, manifest, profile, files = untrusted_manifest
    files[name].write_bytes(b'{"replacement": true}')
    manifest['artifacts'][name]['sha256'] = hashlib.sha256(files[name].read_bytes()).hexdigest()
    save(path, manifest)
    with pytest.raises(ValueError, match='artifact differs from reviewed producer'):
        inputs.capture(path, 'torch', 'ascend', [FILE], PROFILE)


def test_all_sealed_artifacts_still_need_a_successful_real_producer(untrusted_manifest):
    path, *_ = untrusted_manifest
    with pytest.raises(ValueError, match='producer did not complete its full guards'):
        inputs.capture(path, 'torch', 'ascend', [FILE], PROFILE)


@pytest.mark.parametrize(
    'fault', ['candidate', 'cpu', 'node-subset', 'extra-file', 'wrong-profile', 'default-device']
)
def test_argument_state_cannot_expand_execution_scope(untrusted_manifest, fault):
    path, *_ = untrusted_manifest
    backend, device, nodes, profile, default = 'torch', 'ascend', [FILE], PROFILE, False
    if fault == 'candidate':
        backend = 'jittor'
    elif fault == 'cpu':
        device = 'cpu'
    elif fault == 'node-subset':
        nodes = [FILE + '::TestMegatronArgs::test_megatron_import']
    elif fault == 'extra-file':
        nodes.append('tests/megatron/test_ray_gkd.py')
    elif fault == 'wrong-profile':
        profile = None
    else:
        default = True
    with pytest.raises(ValueError, match='only the complete reviewed Native'):
        inputs.capture(path, backend, device, nodes, profile, default)


@pytest.mark.parametrize(
    'value',
    [[], None, {'schema_version': True, 'kind': inputs.KIND}, {'schema_version': 1, 'kind': 'checkpoint'}],
)
def test_manifest_type_and_role_are_explicit(tmp_path, value):
    path = tmp_path / 'manifest.json'
    save(path, value)
    with pytest.raises(ValueError, match='unknown manifest kind/schema'):
        inputs.capture(path, 'torch', 'ascend', [FILE], PROFILE)


def test_copy_preserves_original_bytes_and_rejects_extra_payload(tmp_path):
    original = tmp_path / 'original.json'
    payload = b'{ "model" : "config-only", "integer" : 1 }\n'
    original.write_bytes(payload)
    receipt = {
        'relative_directory': 'original-test-directory',
        'argument_file': {
            'path': str(original),
            'bytes': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest(),
        },
    }
    destination = tmp_path / 'project'
    destination.mkdir()
    copied = inputs.materialize(destination, receipt)
    assert (destination / 'original-test-directory/args.json').read_bytes() == payload
    assert inputs.verify_materialized(destination, receipt) == copied
    (destination / 'original-test-directory/weights.bin').write_bytes(b'unreviewed')
    with pytest.raises(ValueError, match='materialized argument directory differs'):
        inputs.verify_materialized(destination, receipt)


@pytest.mark.parametrize('name', ['..', '../outside', 'a/b', 'a\\b', 'C:outside', '.'])
def test_copy_and_verification_reject_directory_escape(tmp_path, name):
    receipt = {'relative_directory': name, 'argument_file': {'path': str(tmp_path / 'unused')}}
    with pytest.raises(ValueError, match='invalid materialization directory'):
        inputs.materialize(tmp_path, receipt)
    with pytest.raises(ValueError, match='invalid materialization directory'):
        inputs.verify_materialized(tmp_path, receipt)


@pytest.mark.parametrize(
    'field', ['argument_state_before', 'argument_state_after', 'launcher_argument_state']
)
def test_unrequested_input_receipts_are_rejected(field):
    record = {field: {'forged': True}}
    with pytest.raises(ValueError, match='unrequested argument input evidence'):
        inputs.verify_record(record)


def test_parent_worker_binding_reopens_input_and_rejects_changed_copy(tmp_path, monkeypatch):
    # This isolates receipt composition. Real producer capture is separately
    # exercised by the compute input-filecheck, never by this host fixture.
    fresh = {
        'relative_directory': 'original-test-directory',
        'argument_file': {'sha256': 'a' * 64},
        'profile_lock_sha256': hashlib.sha256(inputs.PROFILE_LOCK.read_bytes()).hexdigest(),
    }
    monkeypatch.setattr(inputs, 'capture', lambda *args: copy.deepcopy(fresh))
    before = dict(
        fresh,
        materialized_directory=str(tmp_path / 'original-test-directory'),
        copied_files={'args.json': 'a' * 64},
    )
    record = {
        'kind': 'official-tests',
        'requested_argument_state': str(tmp_path / 'manifest.json'),
        'backend': 'torch',
        'device': 'ascend',
        'default_device_scope': False,
        'selected_nodes': [FILE],
        'unit_profile': PROFILE,
        'argument_state_before': before,
        'argument_state_after': copy.deepcopy(before),
        'execution_configuration': {'argument_state_input': before},
        'launcher_argument_state': {'before': before, 'after': copy.deepcopy(before)},
        'measurement_source_sha256': {
            'tools/argument_inputs.py': hashlib.sha256(Path(inputs.__file__).read_bytes()).hexdigest(),
            'support/argument-input-profiles.json': fresh['profile_lock_sha256'],
        },
    }
    assert inputs.verify_record(record, before) == before
    record['argument_state_after']['copied_files']['args.json'] = 'b' * 64
    with pytest.raises(ValueError, match='worker argument input changed'):
        inputs.verify_record(record, before)
