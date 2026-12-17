"""Opt-in pytest support for pinned remote models using pre-4.50 generation APIs."""
import hashlib
import inspect
from pathlib import Path

import pytest


# These checkpoints index past_key_values directly and cannot accept an empty DynamicCache.
SOURCES = {
    'InternLMForCausalLM': {
        '1eef33dc13ae44dae46f47d5f1d543537b6204cda721e6718c315281b26e1dfd',
    },
}


def legacy_class(cls, mixin, original):
    result = original(cls)
    if cls.__name__ not in SOURCES or issubclass(result, mixin):
        return result
    if hasattr(cls, 'generate') or 'prepare_inputs_for_generation' not in vars(cls):
        return result
    digest = hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
    if digest not in SOURCES[cls.__name__]:
        return result
    # The factory's string test for torch.nn.modules.module.Module misses the
    # shim. Use the same Transformers mixin with the old tuple-cache contract.
    return type(cls.__name__, (cls, mixin), {
        '__module__': cls.__module__,
        '_supports_default_dynamic_cache': classmethod(lambda cls: False),
    })


@pytest.fixture(autouse=True)
def legacy_generation(monkeypatch):
    import transformers
    from transformers.models.auto import auto_factory

    if transformers.__version__ != '4.56.2':
        raise RuntimeError('This compatibility fixture requires Transformers 4.56.2')
    original = auto_factory.add_generation_mixin_to_remote_model

    def resolve(cls):
        return legacy_class(cls, auto_factory.GenerationMixin, original)

    monkeypatch.setattr(auto_factory, 'add_generation_mixin_to_remote_model', resolve)
