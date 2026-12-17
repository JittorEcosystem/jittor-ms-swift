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


def test_glm_import_is_source_and_module_scoped(tmp_path, monkeypatch):
    source = b"if sys.platform != 'darwin' and not is_torch_npu_available():\n    raise RuntimeError\n"
    source += (b'class RotaryEmbedding:\n    def init(self, dtype):\n'
               b'        self.register_buffer("inv_freq", inv_freq)\n'
               b'        return self.forward_impl(max_seq_len, self.dim, dtype=self.inv_freq.dtype, device=self.inv_freq.device)\n')
    path = tmp_path / 'modeling_chatglm.py'
    path.write_bytes(source)
    loader = fixture.importlib.machinery.SourceFileLoader('test', str(path))
    get_code = fixture.glm_loader(lambda loader, name: None)
    name = 'transformers_modules.model.modeling_chatglm'
    assert get_code(loader, name) is None
    monkeypatch.setitem(fixture.SOURCES, 'ChatGLMForConditionalGeneration', {hashlib.sha256(source).hexdigest()})
    assert get_code(loader, 'other.modeling_chatglm') is None
    code = get_code(loader, name)
    assert '_jit_set_profiling_mode' in code.co_consts
    assert b'self.cache_dtype = dtype' in fixture.rotary_cache_source(source)
    assert b'dtype=self.cache_dtype if self.cache_dtype is not None else self.inv_freq.dtype' in fixture.rotary_cache_source(source)
    assert path.read_bytes() == source
    assert fixture._legacy_past(None, {'past_key_values': (1,)}) == (1,)


def test_explicit_rotary_dimensions():
    import pytest

    source = b'a.expand(q.shape) + b.expand(k.shape)\n' * 2
    assert fixture.expand_dimensions(source) == b'a.expand(*q.shape) + b.expand(*k.shape)\n' * 2
    with pytest.raises(ValueError):
        fixture.expand_dimensions(source.splitlines()[0])
