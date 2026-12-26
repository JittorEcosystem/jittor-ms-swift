"""Exercise the real SDK snapshot with both supported stdlib descriptor shapes.

The temporary distribution is a host fixture. Neither it nor these tests grant
framework, model, device, or installation qualification.
"""
import importlib.metadata as metadata
import inspect
import sys

import pytest

import runtime_context as runtime


NAME = 'snapshot-cache-invalidation-fixture'


class UnrelatedFinder:
    """Unrelated import and metadata hooks must never service the snapshot."""

    def find_spec(self, fullname, path=None, target=None):
        return None

    def find_distributions(self, context=None):
        raise AssertionError('Snapshot dispatched to unrelated metadata finder')

    def invalidate_caches(self):
        raise AssertionError('Snapshot invalidated an unrelated import finder')


def filesystem_distribution(root):
    directory = root / (NAME.replace('-', '_') + '-1.2.3.dist-info')
    directory.mkdir()
    (directory / 'METADATA').write_bytes(
        ('Metadata-Version: 2.1\nName: ' + NAME + '\nVersion: 1.2.3\n').encode())
    (directory / 'RECORD').write_bytes(b'')
    return directory


def stdlib_invalidation_body():
    descriptor = inspect.getattr_static(metadata.MetadataPathFinder, 'invalidate_caches')
    return descriptor.__func__ if isinstance(descriptor, classmethod) else descriptor


@pytest.mark.parametrize('descriptor_kind', ['legacy-function', 'modern-classmethod'])
def test_snapshot_clears_real_cache_before_each_filesystem_discovery(
        tmp_path, monkeypatch, descriptor_kind):
    directory = filesystem_distribution(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    original_finder = metadata.MetadataPathFinder
    original_descriptor = inspect.getattr_static(original_finder, 'invalidate_caches')
    original_body = stdlib_invalidation_body()
    events = []

    def invalidate_caches(receiver):
        assert (receiver is ObservedFinder if descriptor_kind == 'modern-classmethod'
                else type(receiver) is ObservedFinder)
        # Invoke the actual stdlib cache-clear body, with real FastPath state.
        original_body(receiver)
        events.append(('invalidate', metadata.FastPath.__new__.cache_info().currsize))

    class ObservedFinder(original_finder):
        @classmethod
        def find_distributions(cls, context=None):
            events.append(('discover', metadata.FastPath.__new__.cache_info().currsize))
            # Keep the real filesystem finder and PathDistribution path.
            return original_finder.find_distributions(context)

    descriptor = (classmethod(invalidate_caches)
                  if descriptor_kind == 'modern-classmethod' else invalidate_caches)
    ObservedFinder.invalidate_caches = descriptor
    finder_attributes_before = dict(vars(ObservedFinder))
    monkeypatch.setattr(runtime, 'MetadataPathFinder', ObservedFinder)
    unrelated = UnrelatedFinder()
    meta_path = [unrelated, *sys.meta_path]
    monkeypatch.setattr(sys, 'meta_path', meta_path)
    meta_path_before = tuple(meta_path)

    for _ in range(3):
        metadata.FastPath(str(tmp_path / 'primed-cache-entry'))
        assert metadata.FastPath.__new__.cache_info().currsize > 0
        events.clear()
        identities, errors = runtime.installation_snapshot([NAME, NAME + '-absent'])
        assert errors == {}
        assert identities[NAME]['version'] == '1.2.3'
        assert identities[NAME]['metadata_directory']['resolved_path'] == str(directory.resolve())
        assert identities[NAME + '-absent'] is None
        assert [event[0] for event in events] == ['invalidate', 'discover', 'discover']
        assert events[:2] == [('invalidate', 0), ('discover', 0)]
        assert all(vars(ObservedFinder)[key] is value
                   for key, value in finder_attributes_before.items())
        assert set(vars(ObservedFinder)) == set(finder_attributes_before)
        assert inspect.getattr_static(original_finder, 'invalidate_caches') is original_descriptor
        assert metadata.MetadataPathFinder is original_finder
        assert sys.meta_path is meta_path
        assert tuple(sys.meta_path) == meta_path_before


def test_actual_stdlib_snapshot_clears_cache_without_mutating_descriptors(monkeypatch):
    finder = metadata.MetadataPathFinder
    descriptor = inspect.getattr_static(finder, 'invalidate_caches')
    assert runtime.MetadataPathFinder is finder
    meta_path = [UnrelatedFinder(), *sys.meta_path]
    monkeypatch.setattr(sys, 'meta_path', meta_path)
    original_members = tuple(meta_path)
    for _ in range(3):
        metadata.FastPath('actual-stdlib-cache-clear-host-fixture')
        assert metadata.FastPath.__new__.cache_info().currsize > 0
        assert runtime.installation_snapshot([]) == ({}, {})
        assert metadata.FastPath.__new__.cache_info().currsize == 0
        assert metadata.MetadataPathFinder is finder
        assert inspect.getattr_static(finder, 'invalidate_caches') is descriptor
        assert sys.meta_path is meta_path
        assert tuple(sys.meta_path) == original_members


@pytest.mark.parametrize('descriptor_kind', ['legacy-function', 'modern-classmethod'])
def test_cache_invalidation_failure_propagates_before_discovery(monkeypatch, descriptor_kind):
    failure = RuntimeError('cache invalidation failure host fixture')

    def invalidate_caches(receiver):
        raise failure

    class BrokenFinder(metadata.MetadataPathFinder):
        @classmethod
        def find_distributions(cls, context=None):
            raise AssertionError('Discovery ran after cache invalidation failed')

    BrokenFinder.invalidate_caches = (
        classmethod(invalidate_caches)
        if descriptor_kind == 'modern-classmethod' else invalidate_caches)
    descriptor = inspect.getattr_static(BrokenFinder, 'invalidate_caches')
    monkeypatch.setattr(runtime, 'MetadataPathFinder', BrokenFinder)
    with pytest.raises(RuntimeError) as caught:
        runtime.installation_snapshot([NAME])
    assert caught.value is failure
    assert inspect.getattr_static(BrokenFinder, 'invalidate_caches') is descriptor
