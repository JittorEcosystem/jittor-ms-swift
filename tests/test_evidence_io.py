"""The observer split must preserve byte identity and distinguish older receipts."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

import asset_access
import asset_files
import evidence_io
import generated_outputs
import unit_integration
from test_cache_directory_aliases import layout, record


ROOT = Path(__file__).resolve().parents[1]
HISTORY = (ROOT / 'support/results.json').read_bytes()
GUARD = json.loads(HISTORY)['workflow_tool_sha256']


def test_streaming_binary_and_stable_json(tmp_path):
    value = {'中': [True, 1, None], 'A': {'raw': 'é'}}
    expected = '{"A":{"raw":"é"},"中":[true,1,null]}'
    assert evidence_io.canonical_json(value) == expected
    assert evidence_io.payload_sha256(value) == hashlib.sha256(expected.encode()).hexdigest()
    with pytest.raises(ValueError):
        evidence_io.canonical_json(float('nan'))
    path = tmp_path / 'binary'
    path.write_bytes(bytes(range(256)) * 997)
    for size in (1, 11, 4096, 1024 * 1024):
        assert evidence_io.file_sha256(path, chunk_size=size) == hashlib.sha256(path.read_bytes()).hexdigest()
    for bad in (False, 0, -1):
        with pytest.raises(ValueError):
            evidence_io.file_sha256(path, chunk_size=bad)


def test_identical_replacement_during_digest_is_detected(tmp_path, monkeypatch):
    path = tmp_path / 'input'
    other = tmp_path / 'new'
    for candidate in path, other:
        candidate.write_bytes(b'same data')

    def replace(path, **options):
        result = evidence_io.file_sha256(path, **options)
        other.replace(path)
        return result

    monkeypatch.setattr(asset_files, 'file_sha256', replace)
    with pytest.raises(ValueError, match='changed during hashing'):
        asset_access._file(path)


def test_alias_observer_requires_every_split_source_or_published_legacy_source(tmp_path):
    path, *_ = layout(tmp_path)
    current = record(path, asset_access.snapshot(path))
    assert asset_access.verify_alias_record(current)['device_support_granted'] is False
    for name in asset_access.ASSET_SOURCES:
        corrupt = copy.deepcopy(current)
        del corrupt['measurement_source_sha256'][name]
        with pytest.raises(ValueError, match='source differs'):
            asset_access.verify_alias_record(corrupt)
    current['measurement_source_sha256']['tools/asset_access.py'] = GUARD['tools/asset_access.py']
    with pytest.raises(ValueError, match='generations'):
        asset_access.verify_alias_record(current)
    current['measurement_source_sha256'] = {'tools/asset_access.py': GUARD['tools/asset_access.py']}
    assert asset_access.verify_alias_record(current)['device_support_granted'] is False


def test_original_diagnostic_receipt_retains_its_exact_observer(tmp_path):
    nodes = ['tests/general/test_arch.py']
    target = tmp_path / 'kept'
    work = tmp_path / 'work'
    work.mkdir()
    (work / 'model_arch.jsonl').write_bytes(b'{}\n')
    receipt = generated_outputs.capture(work, target, nodes)
    raw = {'selected_nodes': nodes, 'generated_outputs': receipt}
    assert generated_outputs.verify_record(raw) == receipt
    receipt['hash_source_sha256'] = '0' * 64
    with pytest.raises(ValueError):
        generated_outputs.verify_record(raw)
    receipt['observer_sha256'] = GUARD['tools/generated_outputs.py']
    with pytest.raises(ValueError):
        generated_outputs.verify_record(raw)
    del receipt['hash_source_sha256']
    assert generated_outputs.verify_record(raw) == receipt
    (target / 'model_arch.jsonl').write_bytes(b'[]\n')
    with pytest.raises(ValueError, match='changed'):
        generated_outputs.verify_record(raw)


@pytest.mark.parametrize('change', ['historical', 'helper', 'observer', 'reused'])
def test_observer_bridge_never_substitutes_an_older_recipe_identity(change):
    marker = json.loads((ROOT / 'support/source-qualification.json').read_bytes())
    if change == 'historical':
        marker['historical_results_sha256'] = '0' * 64
    elif change == 'helper':
        del marker['workflow_source_additions']['tools/evidence_io.py']
    elif change == 'observer':
        marker['workflow_source_updates'][unit_integration.SOURCE]['historical_sha256'] = '0' * 64
    else:
        marker['historical_evidence_reused_for_new_source'] = True
    with pytest.raises(ValueError):
        unit_integration._validate_observers(marker, HISTORY, GUARD)
