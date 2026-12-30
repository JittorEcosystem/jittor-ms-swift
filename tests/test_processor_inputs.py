"""Processor input host contracts; fixtures grant no official/device acceptance."""

import json
from pathlib import Path

import pytest

import asset_access
import processor_inputs as processor
import upstream_inventory
from _processor_fixture import processor_fixture, save


def test_production_profile_locks_real_batch_and_sdk_without_server_paths():
    value = json.loads(processor.PROFILE_LOCK.read_bytes())['profiles']['swift-processors-7768-v1']
    assert value['source_commit'] == '4e1143b530770784a3dbd8806e31ad6a3d2a1ec9'
    assert value['job'] == 7768 and len(value['models']) == 9 and value['payload_files'] == 173
    assert value['payload_bytes'] == 204437808 and value['installation_versions']['trl'] == '0.26.2'
    assert list(value['model_payloads']) == value['models']
    assert [entry['files'] for entry in value['model_payloads'].values()] == [
        27,
        25,
        13,
        11,
        13,
        23,
        32,
        15,
        14,
    ]
    assert sum(entry['files'] for entry in value['model_payloads'].values()) == value['payload_files']
    assert sum(entry['bytes'] for entry in value['model_payloads'].values()) == value['payload_bytes']
    assert len(value['artifacts_sha256']) == 8
    assert value['sdk_source_sha256'] == upstream_inventory.expected_payload()[value['sdk_source']]
    assert '/home/' not in json.dumps(value)


def test_typed_processor_receipt_reopens_full_source_originals_and_payloads(tmp_path, monkeypatch):
    item = processor_fixture(tmp_path, monkeypatch)
    before = asset_access.snapshot(item.manifest)
    assert before['verified'], before['errors']
    after = asset_access.snapshot(item.manifest, before)
    assert after['verified'] and after['changes'] == dict(added=[], removed=[], modified=[])
    receipt = after['input_receipts'][0]
    assert receipt['kind'] == 'processor-only-v1' and len(receipt['models']) == 9
    assert receipt['payload_files'] == 36 and receipt['sdk_identity']['source_files'] == 2
    assert len(receipt['original_artifacts']) == 8 and receipt['device_support_granted'] is False
    assert receipt['remote_content_immutability_proven'] is False
    assert 'dataset' not in receipt and 'rows' not in receipt


@pytest.mark.parametrize(
    'name',
    [
        'progress',
        'completion',
        'installation_before',
        'installation_after',
        'generator',
        'terminal',
        'submission',
        'batch',
    ],
)
def test_changed_original_artifact_is_rejected_even_with_declared_hash_resigned(tmp_path, monkeypatch, name):
    item = processor_fixture(tmp_path, monkeypatch)
    with item.artifacts[name].open('ab') as stream:
        stream.write(b'\n')
    item.resign_envelope(
        lambda value: value['artifacts'][name].update(sha256=asset_access._sha(item.artifacts[name]))
    )
    assert not asset_access.snapshot(item.manifest)['verified']


@pytest.mark.parametrize(
    'name', ['config.json', 'tokenizer.json', 'remote_processor.py', 'encoding/tests/test_output_1.txt']
)
def test_each_payload_family_is_immutable(tmp_path, monkeypatch, name):
    item = processor_fixture(tmp_path, monkeypatch)
    path = Path(item.rows[0]['snapshot_path']) / name
    path.write_bytes(b'changed bytes')
    assert not asset_access.snapshot(item.manifest)['verified']


@pytest.mark.parametrize(
    'fault',
    [
        'missing-immutable',
        'extra-code',
        'model-list',
        'payload-digest',
        'unknown-profile',
        'unknown-kind',
        'untyped',
    ],
)
def test_incomplete_or_wrong_typed_scope_cannot_be_a_dataset_workaround(tmp_path, monkeypatch, fault):
    item = processor_fixture(tmp_path, monkeypatch)
    if fault == 'missing-immutable':
        item.value['immutable_files'].pop()
        save(item.manifest, item.value)
    elif fault == 'extra-code':
        (Path(item.rows[0]['snapshot_path']) / 'unreviewed.py').write_text('# extra')
    elif fault == 'model-list':
        item.resign_envelope(lambda value: value['models'].pop())
    elif fault == 'payload-digest':
        item.resign_envelope(lambda value: value.update(payload_manifest_sha256='0' * 64))
    elif fault == 'unknown-profile':
        item.resign_envelope(lambda value: value.update(profile_id='unreviewed'))
    elif fault == 'unknown-kind':
        item.value['input_receipts'][0]['kind'] = 'processor-only-v999'
        save(item.manifest, item.value)
    else:
        item.value['input_receipts'][0].pop('kind')
        save(item.manifest, item.value)
    assert not asset_access.snapshot(item.manifest)['verified']


@pytest.mark.parametrize(
    'fault',
    [
        'completion',
        'policy',
        'metadata',
        'model-count',
        'model-list',
        'weights-flag',
        'failed-model',
        'missing-source',
    ],
)
def test_rehashed_fixture_records_still_need_clean_semantics(tmp_path, monkeypatch, fault):
    item = processor_fixture(tmp_path, monkeypatch)
    if fault == 'completion':
        item.resign('completion', lambda value: value.update(status='asset_failures'))
    elif fault == 'policy':
        item.resign('completion', lambda value: value.update(policy_events=[{'event': 'pip'}]))
    elif fault == 'metadata':
        item.resign('installation_after', lambda value: value['trl'].update(version='0.0'))
    elif fault == 'model-count':
        item.resign('completion', lambda value: value.update(model_count=True))
    elif fault == 'model-list':
        item.resign('progress', lambda value: value['models'][0].update(model='wrong/model'))
    elif fault == 'weights-flag':
        item.resign('progress', lambda value: value['models'][0].update(download_model=True))
    elif fault == 'failed-model':
        item.resign('progress', lambda value: value['models'][0].update(status='failed'))
    else:
        item.resign('completion', lambda value: value['upstream_source_sha256'].pop('utils/hub_utils.py'))
    assert not asset_access.snapshot(item.manifest)['verified']


@pytest.mark.parametrize('fault', ['failed-state', 'nonzero-exit', 'wrong-job', 'submission', 'batch-chain'])
def test_completion_labels_do_not_replace_actual_lifecycle_provenance(tmp_path, monkeypatch, fault):
    item = processor_fixture(tmp_path, monkeypatch)
    if fault == 'failed-state':
        item.resign('terminal', lambda value: value.update(state='FAILED'))
    elif fault == 'nonzero-exit':
        item.resign(
            'terminal',
            lambda value: value.update(
                actual_scheduler_response='JobId=7768 JobState=COMPLETED ExitCode=1:0'
            ),
        )
    elif fault == 'wrong-job':
        item.resign('terminal', lambda value: value.update(job=True))
    elif fault == 'submission':
        item.resign('submission', lambda value: value.update(actual_sbatch_response='another-job'))
    else:
        item.resign('submission', lambda value: value.update(batch_sha256='0' * 64))
    assert not asset_access.snapshot(item.manifest)['verified']


@pytest.mark.parametrize('fault', ['metadata', 'source'])
def test_retained_real_installation_and_sdk_source_are_reopened(tmp_path, monkeypatch, fault):
    item = processor_fixture(tmp_path, monkeypatch)
    path = item.metadata['ms-swift'] / 'RECORD' if fault == 'metadata' else item.source / 'utils/hub_utils.py'
    path.write_bytes(path.read_bytes() + b'\nchanged\n')
    assert not asset_access.snapshot(item.manifest)['verified']


def test_cache_bookkeeping_changes_are_retained_without_freezing_them_as_payload(tmp_path, monkeypatch):
    item = processor_fixture(tmp_path, monkeypatch)
    before = asset_access.snapshot(item.manifest)
    root = Path(item.rows[0]['snapshot_path'])
    (root / '.msc').write_bytes(b'refreshed Hub metadata')
    (root / '.mvn').write_bytes(b'new revision lookup')
    (root / 'refresh.lock').write_bytes(b'lock')
    after = asset_access.snapshot(item.manifest, before)
    assert after['verified'], after['errors']
    assert len(after['changes']['added']) == 3
    assert after['input_receipts'] == before['input_receipts']
    assert after['remote_content_immutability_proven'] is False


def test_processor_source_paths_cannot_redirect_into_checkout(tmp_path, monkeypatch):
    item = processor_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(asset_access, 'ROOT', item.artifacts['progress'].parent)
    assert not asset_access.snapshot(item.manifest)['verified']


def test_envelope_creation_never_overwrites_history_or_writes_into_models(tmp_path, monkeypatch):
    item = processor_fixture(tmp_path, monkeypatch)
    old = {name: path.read_bytes() for name, path in item.artifacts.items()}
    with pytest.raises(ValueError, match='new and external'):
        processor.create_envelope(item.profile_id, item.artifacts, item.artifacts['progress'])
    with pytest.raises(ValueError, match='snapshots or installations'):
        processor.create_envelope(
            item.profile_id, item.artifacts, Path(item.rows[0]['snapshot_path']) / 'new.json'
        )
    assert old == {name: path.read_bytes() for name, path in item.artifacts.items()}


@pytest.mark.parametrize('field', ['files', 'bytes'])
def test_reviewed_per_model_counts_cannot_be_substituted_by_matching_total(tmp_path, monkeypatch, field):
    item = processor_fixture(tmp_path, monkeypatch)
    first, second = item.profile['models'][:2]
    item.profile['model_payloads'][first][field] += 1
    item.profile['model_payloads'][second][field] -= 1
    assert (
        sum(v[field] for v in item.profile['model_payloads'].values())
        == item.profile['payload_files' if field == 'files' else 'payload_bytes']
    )
    save(processor.PROFILE_LOCK, dict(schema_version=1, profiles={item.profile_id: item.profile}))
    result = asset_access.snapshot(item.manifest)
    assert not result['verified'] and 'per-model' in result['errors'][0]['error']
