"""Explicit Qwen2-Audio input compatibility for the pinned Swift/HF recipe.

Importing this module does not import a tensor library or register a template.
The context uses Swift's public template registry. Original feature extraction,
collation, model, attention and cache implementations remain unchanged.
"""
from contextlib import contextmanager
from copy import copy
from hashlib import sha256
from importlib import metadata
import base64
import inspect
import json
import os
from pathlib import Path
import sys
from threading import RLock

_VERSIONS = {'ms-swift': '4.5.2', 'transformers': '4.57.6'}
_TEMPLATE_SHA = '091e6d37aec6499a8c3e4d19fe3ef22f9d31d774d71d4c590dcbe1f0f32ca3d4'
_CACHE_VERSION = '+qwen2-audio-hf4576-inputs-v1'
_LOCK = RLock()
_ACTIVE = None
_COMPAT_CLASS = None


def _versions():
    actual = {name: metadata.version(name) for name in _VERSIONS}
    if actual != _VERSIONS:
        raise ValueError('Qwen2-Audio input adapter supports only ' + repr(_VERSIONS) + '; got ' + repr(actual))
    return actual


def _sdk_identity():
    """Require the imported module to be owned by a genuine installed RECORD."""
    module = Path(__file__).resolve(strict=True)
    raw = module.read_bytes()
    owners = set(metadata.packages_distributions().get(__package__.split('.')[0], []))
    matches = []
    for name in sorted(owners):
        dist = metadata.distribution(name)
        for member in dist.files or []:
            path = Path(dist.locate_file(member)).resolve(strict=False)
            if path != module:
                continue
            expected = base64.urlsafe_b64encode(sha256(raw).digest()).decode().rstrip('=')
            if member.hash is None or member.hash.mode != 'sha256' or member.hash.value != expected or member.size != len(raw):
                raise ValueError('Installed audio adapter differs from its genuine RECORD')
            directory = Path(dist._path).resolve(strict=True)
            facts = {}
            for filename in ('METADATA', 'RECORD', 'direct_url.json'):
                payload = (directory / filename).read_bytes()
                facts[filename] = {'path': str(directory / filename), 'bytes': len(payload),
                                   'sha256': sha256(payload).hexdigest()}
            matches.append({'distribution': name, 'version': dist.version,
                'module': {'path': str(module), 'bytes': len(raw), 'sha256': sha256(raw).hexdigest()},
                'metadata': facts, 'PEP610': json.loads((directory / 'direct_url.json').read_bytes()),
                'default_dependency_closure_qualified': False})
    if len(matches) != 1:
        raise ValueError('Audio adapter must resolve to exactly one genuine installed module owner; raw checkout imports are not admitted')
    return matches[0]


def audio_token_lengths(frame_lengths):
    """The exact integer length rule in HF4.57.6 Qwen2AudioProcessor.__call__."""
    result = []
    for length in frame_lengths:
        if type(length) is not int or length < 0:
            raise ValueError('Audio frame lengths must be nonnegative integers')
        input_length = (length - 1) // 2 + 1
        result.append((input_length - 2) // 2 + 1)
    return result


def expand_audio_inputs(encoded, frame_lengths, *, audio_id, bos_id, eos_id):
    """Expand one unpadded example, preserving every non-token payload object.

    The frozen Swift renderer brackets each audio slot with BOS/EOS. A region
    must contain either the original one placeholder or the exact HF-expanded
    count. Mixed original/already-expanded regions are supported without repeat
    expansion. Padding/position/cache construction stays in the stock collator
    and generation pipeline, after this method returns.
    """
    expected = audio_token_lengths(frame_lengths)
    if not expected:
        return encoded, {'audio_count': 0, 'changed': False}
    if len({audio_id, bos_id, eos_id}) != 3 or any(type(v) is not int for v in (audio_id, bos_id, eos_id)):
        raise ValueError('Distinct actual audio/BOS/EOS token IDs are required')
    ids = encoded.get('input_ids')
    if type(ids) is not list or any(type(v) is not int for v in ids):
        raise ValueError('The per-example encoder must return a flat integer input_ids list')
    for name in ('position_ids', 'cache_position', 'inputs_embeds'):
        if encoded.get(name) is not None:
            raise ValueError('Audio placeholders must be expanded before ' + name + ' is constructed')
    aligned = ['labels', 'loss_scale', 'attention_mask', 'attention_mask_2d',
               'token_type_ids', 'mm_token_type_ids', 'mm_mask']
    fields = {'input_ids': ids}
    for name in aligned:
        value = encoded.get(name)
        if value is not None:
            if type(value) is not list or len(value) != len(ids):
                raise ValueError('Misaligned per-example token field: ' + name)
            fields[name] = value
    regions = []
    cursor = 0
    while cursor < len(ids):
        value = ids[cursor]
        if value == bos_id:
            end = cursor + 1
            while end < len(ids) and ids[end] == audio_id:
                end += 1
            if end == len(ids) or ids[end] != eos_id:
                raise ValueError('Malformed or nested audio BOS/placeholder/EOS region')
            regions.append((cursor + 1, end))
            cursor = end + 1
        elif value in (audio_id, eos_id):
            raise ValueError('Audio placeholder/EOS outside its rendered BOS/EOS region')
        else:
            cursor += 1
    if len(regions) != len(expected):
        raise ValueError('Audio feature rows and rendered audio regions differ')
    changes = []
    for (start, end), count in zip(regions, expected):
        current = end - start
        if current == count:
            continue
        if current != 1:
            raise ValueError('Audio region is neither original nor already correctly expanded')
        changes.append((start, end, count))
    summary = {'audio_count': len(expected), 'frame_lengths': list(frame_lengths),
               'audio_token_lengths': expected, 'input_tokens_before': len(ids),
               'changed': bool(changes)}
    if not changes:
        summary['input_tokens_after'] = len(ids)
        return encoded, summary
    result = dict(encoded)
    for name, values in fields.items():
        output, cursor = [], 0
        for start, end, count in changes:
            output.extend(values[cursor:start])
            fill = audio_id if name == 'input_ids' else -100 if name == 'labels' else True if name == 'mm_mask' else values[start]
            output.extend([fill] * count)
            cursor = end
        output.extend(values[cursor:])
        result[name] = output
    summary['input_tokens_after'] = len(result['input_ids'])
    return result, summary


def _notify(summary):
    with _LOCK:
        if _ACTIVE is None or _ACTIVE['pid'] != os.getpid():
            raise RuntimeError('Audio input template used outside its process-local runtime context')
        for record in _ACTIVE['consumers'].values():
            record['calls'].append(dict(summary))


class _AudioInputMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Old tokenization caches must not conceal the changed input format.
        self._version += _CACHE_VERSION

    def _encode(self, inputs):
        encoded = super()._encode(inputs)  # original Swift encode/feature extraction, once
        if not getattr(inputs, 'audios', None) or self.mode in {'vllm', 'lmdeploy', 'sglang'}:
            return encoded
        mask = encoded.get('feature_attention_mask')
        if mask is None:
            raise ValueError('Original encoder returned no feature_attention_mask for audio')
        lengths = mask.sum(-1).tolist()  # identical public operation used by HF Processor
        if len(lengths) != len(inputs.audios):
            raise ValueError('Original audio list and extracted feature rows differ')
        processor, tokenizer = self.processor, self.processor.tokenizer
        result, summary = expand_audio_inputs(encoded, lengths,
            audio_id=tokenizer.convert_tokens_to_ids(processor.audio_token),
            bos_id=tokenizer.convert_tokens_to_ids(processor.audio_bos_token),
            eos_id=tokenizer.convert_tokens_to_ids(processor.audio_eos_token))
        _notify(summary)
        return result


def _template_api():
    from swift.template import TEMPLATE_MAPPING, register_template
    from swift.template.templates.qwen import Qwen2AudioTemplate
    filename = inspect.getsourcefile(Qwen2AudioTemplate)
    if filename is None or sha256(Path(filename).read_bytes()).hexdigest() != _TEMPLATE_SHA:
        raise ValueError('Qwen2AudioTemplate differs from the supported frozen Swift source')
    return TEMPLATE_MAPPING, register_template, Qwen2AudioTemplate


def _frontend_class(original):
    global _COMPAT_CLASS
    if _COMPAT_CLASS is None:
        _COMPAT_CLASS = type('Qwen2AudioHFInputsTemplate', (_AudioInputMixin, original),
                             {'__module__': __name__})
    if _COMPAT_CLASS.__bases__ != (_AudioInputMixin, original):
        raise RuntimeError('Audio template class identity changed')
    return _COMPAT_CLASS


def __getattr__(name):
    # A spawned tokenizer/collator can resolve the genuine public SDK class.
    # The acceptance bootstrap still enters the real runtime before unpickling.
    if name == 'Qwen2AudioHFInputsTemplate':
        _versions()
        _sdk_identity()
        return _frontend_class(_template_api()[2])
    raise AttributeError(name)


def _after_fork():
    global _LOCK, _ACTIVE
    if _ACTIVE is not None:
        state = _ACTIVE
        if state['mapping'].get('qwen2_audio') is state['replacement']:
            state['register'](state['original'], exist_ok=True)
    _ACTIVE, _LOCK = None, RLock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def qwen2_audio_processor_inputs():
    """Use the public Swift registry during one verified Native or Jittor runtime.

    Scope is exactly Swift4.5.2/HF4.57.6. This SDK frontend does not rewrite the
    original ModelMeta.requires range or claim that its old range is satisfied.
    """
    global _ACTIVE
    versions = _versions()
    sdk_identity = _sdk_identity()
    mapping, register, original_class = _template_api()
    record = {'schema': 'qwen2-audio-HF4576-processor-input-adapter-v1',
              'pid': os.getpid(), 'versions': versions, 'template_source_sha256': _TEMPLATE_SHA,
              'installed_adapter': sdk_identity,
              'original_ModelMeta_requires_unchanged': True, 'model_or_math_replaced': False,
              'calls': [], 'lease_released': False, 'registry_restored': False}
    lease = object()
    with _LOCK:
        if _ACTIVE is None:
            original = mapping['qwen2_audio']
            if original.template_cls is not original_class:
                raise ValueError('An independently registered custom audio template is outside this adapter')
            replacement = copy(original)
            replacement.template_cls = _frontend_class(original_class)
            register(replacement, exist_ok=True)
            _ACTIVE = {'pid': os.getpid(), 'mapping': mapping, 'register': register,
                       'original': original, 'replacement': replacement, 'consumers': {}}
        state = _ACTIVE
        if state['pid'] != os.getpid() or mapping['qwen2_audio'] is not state['replacement']:
            raise RuntimeError('Process-local audio template registration ownership changed')
        state['consumers'][lease] = record
    try:
        yield record
    finally:
        primary = sys.exc_info()[1]
        try:
            with _LOCK:
                if _ACTIVE is not state or state['consumers'].pop(lease, None) is not record:
                    raise RuntimeError('Audio template context ownership changed')
                if not state['consumers']:
                    _ACTIVE = None
                    if mapping.get('qwen2_audio') is not state['replacement']:
                        raise RuntimeError('Audio template registry changed; refusing to overwrite another registration')
                    register(state['original'], exist_ok=True)
                    record['registry_restored'] = True
                record['lease_released'] = True
        except Exception as error:
            record['restore_error'] = {'type': type(error).__name__, 'message': str(error)}
            if primary is None:
                raise
