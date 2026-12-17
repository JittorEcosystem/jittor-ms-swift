"""Opt-in pytest support for pinned remote models using pre-4.50 generation APIs."""
import hashlib
import importlib.machinery
import inspect
import sys
from pathlib import Path

import pytest


# These checkpoints index past_key_values directly and cannot accept an empty DynamicCache.
SOURCES = {
    'ChatGLMForConditionalGeneration': {
        'cb7b04f1ba3026677a714807da539a0abe6437203eb95e1ebd3aeda0ec634a36',
        '81af2349aa38eb9be79470a60021494972ef6bc0f769511330ef029859b67f2f',
    },
    'InternLMForCausalLM': {
        '1eef33dc13ae44dae46f47d5f1d543537b6204cda721e6718c315281b26e1dfd',
    },
}


def _legacy_past(self, outputs, standardize_cache_format=False):
    """Pre-4.41 generation interface used by CodeGeeX4."""
    cache = next((outputs[key] for key in ('past_key_values', 'mems', 'past_buckets_states')
                  if key in outputs), None)
    if standardize_cache_format and hasattr(self, '_convert_to_standard_cache'):
        cache = self._convert_to_standard_cache(cache, batch_size=outputs.logits.shape[0])
    return cache


def expand_dimensions(source):
    """Pass shape components explicitly when Tensor.shape is a NanoVector."""
    for name in (b'q', b'k'):
        expr = b'.expand(' + name + b'.shape)'
        if source.count(expr) != 2:
            raise ValueError('Unexpected InternLM rotary expansion')
        source = source.replace(expr, b'.expand(*' + name + b'.shape)')
    return source


def rotary_cache_source(source):
    """Keep the configured cache storage dtype independent of scalar promotion."""
    init = b'self.register_buffer("inv_freq", inv_freq)'
    forward = b'max_seq_len, self.dim, dtype=self.inv_freq.dtype, device=self.inv_freq.device'
    if source.count(init) != 1 or source.count(forward) != 1:
        raise ValueError('Unexpected GLM frequency buffer')
    # forward_impl computes trigonometry in FP32 and already handles the
    # final cache conversion. Preserve its caller's declared storage dtype.
    source = source.replace(init, init + b'\n        self.cache_dtype = dtype')
    call = b'        return self.forward_impl('
    if source.count(call) != 1:
        raise ValueError('Unexpected GLM rotary forward')
    report = (b'        if not hasattr(self, "_reported_cache_dtype"):\n'
              b'            print("GLM inv_freq and requested cache dtype:", self.inv_freq.dtype, self.cache_dtype, flush=True)\n'
              b'            self._reported_cache_dtype = True\n')
    source = source.replace(call, report + call)
    return source.replace(forward, forward.replace(
        b'dtype=self.inv_freq.dtype', b'dtype=self.cache_dtype if self.cache_dtype is not None else self.inv_freq.dtype'))


def glm_loader(original):
    """Adapt only the two pinned remote module families."""
    def get_code(loader, fullname):
        if not fullname.endswith(('.modeling_chatglm', '.modeling_internlm', '.tokenization_chatglm')) or not fullname.startswith('transformers_modules.'):
            return original(loader, fullname)
        source = Path(loader.path).read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        if fullname.endswith('.tokenization_chatglm'):
            if digest != '8665faf92970e7aab352a6014c22f014df8f243babfd09766da90dee7e5dc39c':
                return original(loader, fullname)
            # Both occurrences annotate return_tensors. Match the base tokenizer,
            # which uses the Transformers enum, not the TorchScript IR type.
            typed = source.replace(b'from torch import TensorType', b'from transformers.utils import TensorType')
            print('CodeGeeX4 tokenizer annotation import:', digest, file=sys.stderr)
            return compile(typed, loader.path, 'exec', dont_inherit=True)
        if fullname.endswith('.modeling_internlm'):
            if digest not in SOURCES['InternLMForCausalLM']:
                return original(loader, fullname)
            print('InternLM explicit rotary expand dimensions:', digest, file=sys.stderr)
            return compile(expand_dimensions(source), loader.path, 'exec', dont_inherit=True)
        if digest not in SOURCES['ChatGLMForConditionalGeneration']:
            return original(loader, fullname)
        guard = b"if sys.platform != 'darwin' and not is_torch_npu_available():"
        if source.count(guard) != 1:
            raise ValueError('Unexpected TorchScript configuration block')
        optional = guard[:-1] + b" and hasattr(torch._C, '_jit_set_profiling_mode'):"
        print('GLM eager-mode TorchScript feature guard:', digest, file=sys.stderr)
        guarded = source.replace(guard, optional)
        return compile(rotary_cache_source(guarded), loader.path, 'exec', dont_inherit=True)

    return get_code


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
    namespace = {
        '__module__': cls.__module__,
        '_supports_default_dynamic_cache': classmethod(lambda cls: False),
    }
    if cls.__name__ == 'ChatGLMForConditionalGeneration' and not hasattr(cls, '_extract_past_from_model_output'):
        namespace['_extract_past_from_model_output'] = _legacy_past
    return type(cls.__name__, (cls, mixin), namespace)


@pytest.fixture(autouse=True)
def legacy_generation(monkeypatch):
    import transformers
    from transformers.models.auto import auto_factory

    if transformers.__version__ != '4.56.2':
        raise RuntimeError('This compatibility fixture requires Transformers 4.56.2')
    loader = importlib.machinery.SourceFileLoader
    monkeypatch.setattr(loader, 'get_code', glm_loader(loader.get_code))
    original = auto_factory.add_generation_mixin_to_remote_model

    def resolve(cls):
        return legacy_class(cls, auto_factory.GenerationMixin, original)

    monkeypatch.setattr(auto_factory, 'add_generation_mixin_to_remote_model', resolve)
