"""Real filesystem alias fixtures; no SDK, models, framework or device claims."""

import copy
import os
from pathlib import Path

import pytest

import asset_access as access
from test_asset_access import manifest, save


def link(path, target):
    try:
        path.symlink_to(target, target_is_directory=True)
    except OSError as error:
        pytest.skip('Directory symlink creation unavailable: ' + str(error))


def layout(tmp_path, policy=True):
    path, value, root, data, receipt = manifest(tmp_path)
    target = root / 'canonical' / 'snapshots' / 'master'
    target.mkdir(parents=True)
    (target / 'config.json').write_text('{"fixture":"original host bytes"}')
    alias = root / 'vendor' / 'Model'
    alias.parent.mkdir()
    link(alias, os.path.relpath(target, alias.parent))
    if policy:
        value['directory_alias_policy'] = access.DIRECTORY_ALIAS_POLICY
        save(path, value)
    return path, value, root, target, alias


def record(path, before, after=None):
    after = copy.deepcopy(before) if after is None else after
    policy = access.policy(True, path, access.offline_environment(True))
    return dict(
        asset_access_policy_before=policy,
        asset_access_policy_after=policy,
        launcher_asset_access_policy=policy,
        network_assets_before=before,
        network_assets_after=after,
        launcher_network_assets={'before': copy.deepcopy(before), 'after': copy.deepcopy(after)},
        measurement_source_sha256={name: access._sha(access.ROOT / name) for name in access.ASSET_SOURCES},
    )


def test_existing_internal_alias_requires_explicit_policy(tmp_path):
    path, _, _, _, _ = layout(tmp_path, False)
    result = access.snapshot(path)
    assert not result['verified'] and 'Symlink cache directories' in result['errors'][0]['error']


def test_complete_canonical_bytes_and_actual_alias_identity_are_bound_once(tmp_path):
    path, _, root, target, alias = layout(tmp_path)
    result = access.snapshot(path)
    assert result['verified'], result['errors']
    assert set(result['cache_files']) == {'0/data.arrow', '0/canonical/snapshots/master/config.json'}
    facts = result['cache_directory_aliases']['0/vendor/Model']
    assert facts['link_target'] == os.readlink(alias)
    assert facts['resolved_target'] == str(target.resolve()) and facts['target_fully_traversed'] is True
    assert facts['link_identity']['st_ino'] == alias.lstat().st_ino
    assert facts['target_identity']['st_ino'] == target.stat().st_ino
    audited = access.verify_alias_record(record(path, result))
    assert audited['before_aliases'] == result['cache_directory_aliases']
    assert audited['device_support_granted'] is False


@pytest.mark.parametrize('policy', [None, True, False, 0, 1, 'allow', 'internal-targets-v2', {}])
def test_unknown_or_wrongly_typed_opt_in_is_rejected(tmp_path, policy):
    path, value, _, _, _ = layout(tmp_path)
    value['directory_alias_policy'] = policy
    save(path, value)
    assert not access.snapshot(path)['verified']


@pytest.mark.parametrize('other_root', [False, True])
def test_external_alias_is_rejected_even_when_another_root_covers_it(tmp_path, other_root):
    path, value, root, target, alias = layout(tmp_path)
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'config.json').write_bytes((target / 'config.json').read_bytes())
    alias.unlink()
    link(alias, outside)
    if other_root:
        value['cache_roots'].append(str(outside))
        save(path, value)
    result = access.snapshot(path)
    assert not result['verified'] and 'escapes' in result['errors'][0]['error']


@pytest.mark.parametrize('target_kind', ['root', 'parent', 'self', 'missing'])
def test_cycles_and_broken_targets_fail_without_following_links(tmp_path, target_kind):
    path, _, root, _, alias = layout(tmp_path)
    alias.unlink()
    target = {'root': root, 'parent': alias.parent, 'self': alias, 'missing': root / 'missing'}[target_kind]
    link(alias, target)
    assert not access.snapshot(path)['verified']


def test_retained_alias_changes_are_separate_from_canonical_payload_changes(tmp_path):
    path, _, root, target, alias = layout(tmp_path)
    before = access.snapshot(path)
    assert before['verified']
    second = root / 'second'
    second.mkdir()
    (second / 'config.json').write_bytes((target / 'config.json').read_bytes())
    alias.unlink()
    link(alias, second)
    after = access.snapshot(path, before)
    assert after['verified'], after['errors']
    assert after['directory_alias_changes'] == {'added': [], 'removed': [], 'modified': ['0/vendor/Model']}
    assert after['changes']['added'] == ['0/second/config.json']


def test_alias_retarget_during_inventory_is_rejected(tmp_path, monkeypatch):
    path, _, root, _, alias = layout(tmp_path)
    second = root / 'second'
    second.mkdir()
    original = access._file
    changed = False

    def file(candidate):
        nonlocal changed
        result = original(candidate)
        if not changed and Path(candidate).name == 'config.json':
            changed = True
            alias.unlink()
            link(alias, second)
        return result

    monkeypatch.setattr(access, '_file', file)
    result = access.snapshot(path)
    assert not result['verified'] and 'changed' in result['errors'][0]['error']


def test_unvisited_alias_target_cannot_supply_an_inventory(tmp_path, monkeypatch):
    path, _, root, _, _ = layout(tmp_path)
    original = os.walk

    def walk(directory, **kwargs):
        for folder, dirs, files in original(directory, **kwargs):
            if Path(folder) == root:
                dirs.remove('canonical')
            yield folder, dirs, files

    monkeypatch.setattr(os, 'walk', walk)
    result = access.snapshot(path)
    assert not result['verified'] and 'not fully traversed' in result['errors'][0]['error']


@pytest.mark.parametrize(
    'fault',
    [
        'worker-before',
        'worker-after',
        'parent-before',
        'parent-after',
        'outside',
        'unvisited',
        'source',
        'all-omitted',
        'manifest',
        'parent-before-failed',
        'parent-after-failed',
    ],
)
def test_audit_rejects_changed_or_omitted_alias_bindings(tmp_path, fault):
    path, value, _, _, _ = layout(tmp_path)
    before = access.snapshot(path)
    assert before['verified']
    raw = record(path, before)
    if fault == 'worker-before':
        raw['network_assets_before']['cache_directory_aliases'] = {}
    elif fault == 'worker-after':
        raw['network_assets_after']['cache_directory_aliases'] = {}
    elif fault == 'parent-before':
        raw['launcher_network_assets']['before']['cache_directory_aliases'] = {}
    elif fault == 'parent-after':
        raw['launcher_network_assets']['after']['cache_directory_aliases'] = {}
    elif fault == 'parent-before-failed':
        raw['launcher_network_assets']['before']['verified'] = False
    elif fault == 'parent-after-failed':
        raw['launcher_network_assets']['after']['verified'] = False
    elif fault == 'source':
        raw['measurement_source_sha256']['tools/asset_access.py'] = '0' * 64
    elif fault == 'manifest':
        value['extra'] = 'different bytes'
        save(path, value)
    elif fault == 'all-omitted':
        for item in (
            raw['network_assets_before'],
            raw['network_assets_after'],
            *raw['launcher_network_assets'].values(),
        ):
            item.pop('directory_alias_policy')
            item.pop('cache_directory_aliases')
    else:
        for item in (
            raw['network_assets_before'],
            raw['network_assets_after'],
            *raw['launcher_network_assets'].values(),
        ):
            facts = item['cache_directory_aliases']['0/vendor/Model']
            if fault == 'outside':
                facts['resolved_target'] = str(tmp_path / 'outside')
            else:
                facts['target_fully_traversed'] = False
    with pytest.raises(ValueError, match='Cache directory alias'):
        access.verify_alias_record(raw)


def test_unrequested_alias_evidence_is_not_accepted_offline(tmp_path):
    path, _, _, _, _ = layout(tmp_path)
    raw = record(path, access.snapshot(path))
    raw['launcher_asset_access_policy'] = None
    with pytest.raises(ValueError, match='explicit live input policy'):
        access.verify_alias_record(raw)


@pytest.mark.parametrize('fault', [None, 'worker', 'parent'])
def test_raw_auditor_binds_alias_receipts_to_the_original_fixture_run(tmp_path, fault):
    from check_unit_evidence import EvidenceAuditError, audit_run
    from test_check_unit_evidence import close_launcher, evidence

    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    path, _, _, _, _ = layout(inputs)
    facts = access.snapshot(path)
    assert facts['verified']
    raw_directory = tmp_path / 'raw'
    raw_directory.mkdir()
    run, expected, _ = evidence(raw_directory, backend='torch')
    run.update(record(path, facts))
    if fault == 'worker':
        run['network_assets_after']['cache_directory_aliases'] = {}
    elif fault == 'parent':
        run['launcher_network_assets']['after']['cache_directory_aliases'] = {}
    close_launcher(run, raw_directory / 'worker.json')
    if fault:
        with pytest.raises(EvidenceAuditError, match='Cache directory alias'):
            audit_run(run, expected)
    else:
        result = audit_run(run, expected)
        assert result['input_directory_aliases']['before_aliases'] == facts['cache_directory_aliases']
        assert result['device_support_granted'] is False
