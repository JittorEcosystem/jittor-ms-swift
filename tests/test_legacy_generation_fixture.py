"""Contract checks only. No model or accelerator acceptance."""
import hashlib
from pathlib import Path

from tools import legacy_generation_fixture as fixture


class Legacy:
    def prepare_inputs_for_generation(self):
        pass


class Generation:
    def generate(self):
        pass


def test_legacy_generation_is_source_pinned(monkeypatch):
    def identity(cls):
        return cls

    resolve = fixture.legacy_class
    assert resolve(Legacy, Generation, identity) is Legacy
    monkeypatch.setitem(fixture.SOURCES, 'Legacy', {'unknown'})
    assert resolve(Legacy, Generation, identity) is Legacy
    monkeypatch.setitem(fixture.SOURCES, 'Legacy', {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    adapted = resolve(Legacy, Generation, identity)
    assert adapted.generate is Generation.generate
    assert adapted.prepare_inputs_for_generation is Legacy.prepare_inputs_for_generation
    assert not adapted._supports_default_dynamic_cache()
    assert not hasattr(Legacy, 'generate')
    assert resolve(Legacy, Generation, lambda cls: adapted) is adapted
