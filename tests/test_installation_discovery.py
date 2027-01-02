"""Real filesystem distributions versus a virtual public metadata finder."""

import importlib.metadata
import sys

import pytest

import runtime_context as runtime
from _framework_receipts import metadata


class VirtualFinder:
    def __init__(self, path):
        self.path = path
        self.calls = 0

    def find_spec(self, *args, **kwargs):
        return None

    def find_distributions(self, context):
        self.calls += 1
        if context.name and runtime._canonical_distribution(context.name) == 'torch':
            return iter([importlib.metadata.PathDistribution(self.path)])
        return iter(())

    def invalidate_caches(self):
        raise AssertionError('The installation observer must not call third-party finder hooks')


def config():
    return {'recipe_versions': {'torch': '2.7.1'}, 'package': 'host-fixture-integration'}


def test_registering_virtual_torch_metadata_does_not_change_the_real_installation(tmp_path, monkeypatch):
    site = tmp_path / 'installed'
    real = metadata(site)
    virtual = metadata(tmp_path / 'shim-resources', '2.11.0', directory='torch_dist_info')
    finder = VirtualFinder(virtual)
    monkeypatch.syspath_prepend(str(site))
    assert importlib.metadata.version('torch') == '2.7.1'
    record = {}
    with runtime._installation_guard(config(), record, required=('torch',)):
        monkeypatch.setattr(sys, 'meta_path', [finder, *sys.meta_path])
        assert importlib.metadata.version('torch') == '2.11.0'
    assert record['installation_identity_verified'] is True
    assert record['installation_identity_changes'] == {}
    assert record['installation_identity_after']['torch']['metadata_directory']['path'] == str(
        real.absolute()
    )
    assert finder.calls == 1  # The explicit public version query, never the guard.


@pytest.mark.parametrize('fault', ['RECORD', 'METADATA', 'direct_url.json'])
def test_virtual_public_version_cannot_hide_actual_torch_metadata_drift(tmp_path, monkeypatch, fault):
    site = tmp_path / 'installed'
    real = metadata(site)
    virtual = metadata(tmp_path / 'shim-resources', '2.11.0', directory='torch_dist_info')
    monkeypatch.syspath_prepend(str(site))
    finder = VirtualFinder(virtual)
    monkeypatch.setattr(sys, 'meta_path', [finder, *sys.meta_path])
    record = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(config(), record, required=('torch',)):
            with (real / fault).open('ab') as stream:
                stream.write(b'\nactual metadata changed\n')
    assert record['installation_identity_verified'] is False
    assert 'torch' in record['installation_identity_changes']
    assert record['installation_identity_before']['torch']['version'] == '2.7.1'
    assert finder.calls == 0


def test_virtual_finder_cannot_supply_a_physically_missing_distribution(tmp_path, monkeypatch):
    site = tmp_path / 'installed'
    site.mkdir()
    virtual = metadata(tmp_path / 'shim-resources', '2.11.0', directory='torch_dist_info')
    finder = VirtualFinder(virtual)
    monkeypatch.setattr(sys, 'path', [str(site)])
    monkeypatch.setattr(sys, 'meta_path', [finder, *sys.meta_path])
    assert importlib.metadata.version('torch') == '2.11.0'
    identities, errors = runtime.installation_snapshot(['torch'])
    assert identities == {'torch': None} and errors == {}
    with pytest.raises(RuntimeError, match='Missing required runtime installation metadata'):
        with runtime._installation_guard(config(), {}, required=('torch',)):
            pytest.fail('virtual-only metadata cannot reach bootstrap')


def test_real_torch_disappearance_is_not_hidden_by_virtual_metadata(tmp_path, monkeypatch):
    site = tmp_path / 'installed'
    real = metadata(site)
    virtual = metadata(tmp_path / 'shim-resources', '2.11.0', directory='torch_dist_info')
    monkeypatch.setattr(sys, 'path', [str(site)])
    monkeypatch.setattr(sys, 'meta_path', [VirtualFinder(virtual), *sys.meta_path])
    record = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(config(), record, required=('torch',)):
            for path in real.iterdir():
                path.unlink()
            real.rmdir()
    assert record['installation_identity_after']['torch'] is None
    assert record['installation_identity_changes']['torch'] == 'disappeared'


def test_same_version_dynamic_path_priority_change_is_a_real_identity_change(tmp_path, monkeypatch):
    first = tmp_path / 'first'
    second = tmp_path / 'second'
    a = metadata(first)
    b = metadata(second)
    monkeypatch.setattr(sys, 'path', [str(first), str(second), *sys.path])
    record = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(config(), record, required=('torch',)):
            assert importlib.metadata.distribution('torch')._path == a
            sys.path[:2] = [str(second), str(first)]
            assert importlib.metadata.distribution('torch')._path == b
    before = record['installation_identity_before']['torch']
    after = record['installation_identity_after']['torch']
    assert before['version'] == after['version'] == '2.7.1'
    assert before['installation_root'] != after['installation_root']
    assert [row['metadata_directory']['path'] for row in before['distribution_candidates'][:2]] == [
        str(a),
        str(b),
    ]
    assert [row['metadata_directory']['path'] for row in after['distribution_candidates'][:2]] == [
        str(b),
        str(a),
    ]
    assert record['installation_search_path_before'] != record['installation_search_path_after']


def test_unrelated_path_insertion_is_visible_without_inventing_installation_drift(tmp_path, monkeypatch):
    site = tmp_path / 'installed'
    metadata(site)
    unrelated = tmp_path / 'shim-path'
    unrelated.mkdir()
    monkeypatch.syspath_prepend(str(site))
    record = {}
    with runtime._installation_guard(config(), record, required=('torch',)):
        sys.path.insert(0, str(unrelated))
    assert record['installation_identity_verified'] is True
    assert record['installation_identity_changes'] == {}
    assert record['installation_search_path_before'] != record['installation_search_path_after']


@pytest.mark.parametrize('change', ['appeared', 'shadowed-metadata-change'])
def test_duplicate_distributions_remain_visible_even_with_the_same_selected_torch(
    tmp_path, monkeypatch, change
):
    first = tmp_path / 'first'
    metadata(first)
    second = tmp_path / 'second'
    b = metadata(second)
    paths = [str(first), *sys.path]
    if change == 'shadowed-metadata-change':
        paths.insert(1, str(second))
    monkeypatch.setattr(sys, 'path', paths)
    record = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(config(), record, required=('torch',)):
            if change == 'appeared':
                sys.path.insert(1, str(second))
            else:
                (b / 'RECORD').write_bytes(b'real shadowed payload changed')
    before = record['installation_identity_before']['torch']
    after = record['installation_identity_after']['torch']
    assert before['metadata_directory'] == after['metadata_directory']
    assert before['metadata_files'] == after['metadata_files']
    assert before['distribution_candidates'] != after['distribution_candidates']
    assert 'distribution_candidates' in record['installation_identity_changes']['torch']


def test_stable_duplicates_and_pkg_info_directory_keep_real_discovery_order(tmp_path, monkeypatch):
    site = tmp_path / 'installed'
    normal = metadata(site)
    legacy = metadata(site, name='legacy-local', directory='legacy_local.egg-info')
    (legacy / 'METADATA').rename(legacy / 'PKG-INFO')
    monkeypatch.setattr(sys, 'path', [str(site), str(site), *sys.path])
    identities, errors = runtime.installation_snapshot(['torch', 'legacy-local'])
    assert errors == {}
    assert [
        row['metadata_directory']['path'] for row in identities['torch']['distribution_candidates'][:2]
    ] == [str(normal), str(normal)]
    assert identities['legacy-local']['metadata_files']['METADATA'] is None
    assert identities['legacy-local']['metadata_files']['PKG-INFO']['sha256']
