"""Same-inode generated redeployment is distinct from installation/source drift."""

import copy
import json
import os
import shutil
import subprocess
import sys

import pytest

import runtime_context as runtime
import runtime_projection as projection
from _projection_fixture import bind, projection_fixture


def _rewrite_in_child(item):
    pairs = [
        (str(item.root / name), value['path'])
        for name, value in item.record['runtime_metadata_projection']['deployed_files'].items()
    ]
    # Real child stdlib file writes; no framework or shim is imported. Advancing
    # mtime via utime makes the test deterministic on coarse network filesystems.
    code = '''import json,os,shutil,sys
for source,target in json.loads(sys.argv[1]):
    old=os.stat(target)
    shutil.copyfile(source,target)
    os.utime(target,ns=(old.st_atime_ns,old.st_mtime_ns+2000000000))
'''
    subprocess.run([sys.executable, '-I', '-c', code, json.dumps(pairs)], check=True)


def _redeployed(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with runtime._installation_guard(item.config, item.record, ('torch',), state):
        bind(item, state)
        _rewrite_in_child(item)
    return item


def test_real_child_same_inode_copy_keeps_both_historical_proofs_and_parent_reopens(tmp_path, monkeypatch):
    item = _redeployed(tmp_path, monkeypatch)
    record = item.record
    before = record['runtime_metadata_projection']
    after = record['runtime_metadata_projection_after']
    assert before != after and before['manifest_sha256'] != after['manifest_sha256']
    assert before['stable_identity_sha256'] == after['stable_identity_sha256']
    assert projection.stable_identity(before) == projection.stable_identity(after)
    assert record['runtime_metadata_projection_timestamp_delta'] == projection.timestamp_delta(before, after)
    assert len(record['runtime_metadata_projection_timestamp_delta']['deployed_files']) == 3
    for name, original in before['deployed_files'].items():
        current = after['deployed_files'][name]
        assert original['inode'] == current['inode'] and original['sha256'] == current['sha256']
        assert original['mtime_ns'] != current['mtime_ns']
    assert record['installation_identity_before'] == record['installation_identity_after']
    assert record['installation_identity_verified'] is True
    assert runtime.installation_receipt_valid(record)
    # A later same-inode touch must not make either retained historical time
    # equal to "now" a prerequisite for rechecking stable file identity.
    old = copy.deepcopy(record)
    target = item.directory / 'METADATA'
    value = target.stat()
    os.utime(target, ns=(value.st_atime_ns, value.st_mtime_ns + 2000000000))
    assert runtime.installation_receipt_valid(record)
    assert record == old


@pytest.mark.parametrize('target', ['original-RECORD', 'original-METADATA', 'source-code', 'source-resource'])
def test_time_only_changes_outside_generated_copies_still_fail(tmp_path, monkeypatch, target):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            bind(item, state)
            paths = {
                'original-RECORD': item.real / 'RECORD',
                'original-METADATA': item.real / 'METADATA',
                'source-code': item.root / 'shim/runtime.py',
                'source-resource': item.root / 'shim/resources/torch_dist_info/METADATA',
            }
            path = paths[target]
            value = path.stat()
            os.utime(path, ns=(value.st_atime_ns, value.st_mtime_ns + 2000000000))
    assert item.record['installation_identity_verified'] is False


@pytest.mark.parametrize(
    'name',
    [
        'shim/resources/torch/__init__.py',
        'shim/resources/torch_dist_info/METADATA',
        'shim/resources/torch_dist_info/top_level.txt',
    ],
)
def test_same_bytes_replacement_of_any_generated_inode_is_rejected(tmp_path, monkeypatch, name):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            bind(item, state)
            path = item.record['runtime_metadata_projection']['deployed_files'][name]['path']
            replacement = path + '.replacement'
            shutil.copyfile(path, replacement)
            os.replace(replacement, path)
    assert not runtime.installation_receipt_valid(item.record)


@pytest.mark.parametrize('fault', ['missing', 'boolean', 'empty', 'wrong'])
def test_timestamp_delta_is_recomputed_not_accepted_as_a_label(tmp_path, monkeypatch, fault):
    item = _redeployed(tmp_path, monkeypatch)
    record = copy.deepcopy(item.record)
    field = 'runtime_metadata_projection_timestamp_delta'
    if fault == 'missing':
        record.pop(field)
    elif fault == 'boolean':
        record[field] = True
    elif fault == 'empty':
        record[field] = {}
    else:
        record[field]['deployed_files'].clear()
    assert not runtime.installation_receipt_valid(record)


@pytest.mark.parametrize('fault', ['mirror', 'raw-after', 'boolean-time', 'history-hash'])
def test_historical_proof_mirror_and_raw_phase_relations_remain_exact(tmp_path, monkeypatch, fault):
    item = _redeployed(tmp_path, monkeypatch)
    record = copy.deepcopy(item.record)
    after = record['runtime_metadata_projection_after']
    if fault == 'raw-after':
        record['installation_discovery']['after']['torch']['distribution_candidates'][0]['metadata_files'][
            'METADATA'
        ]['mtime_ns'] += 1
    elif fault == 'history-hash':
        after['deployed_files']['shim/resources/torch_dist_info/METADATA']['mtime_ns'] += 1
    else:
        after['deployed_files']['shim/resources/torch_dist_info/METADATA']['mtime_ns'] = (
            True if fault == 'boolean-time' else 123
        )
        if fault == 'boolean-time':
            after['distribution_identity']['metadata_files']['METADATA']['mtime_ns'] = True
        after['manifest_sha256'] = projection._digest(
            {k: v for k, v in after.items() if k != 'manifest_sha256'}
        )
        record['runtime_metadata_projection_timestamp_delta'] = projection.timestamp_delta(
            record['runtime_metadata_projection'], after
        )
    assert not runtime.installation_receipt_valid(record)
