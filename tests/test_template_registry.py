"""Host-only ownership and failure contracts for the two opt-in template scopes."""
import collections
from contextlib import contextmanager
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jittor_ms_swift import audio_inputs as audio, janus_inputs as janus


class Template:
    def generate(self, model):
        return model


@contextmanager
def registry(adapter, on_register=None):
    keys = ('qwen2_audio',) if adapter is audio else adapter._TEMPLATE_TYPES
    originals = {key: SimpleNamespace(template_cls=Template, template_type=key, value=object())
                 for key in keys}
    mapping = originals.copy()

    def register(value, *, exist_ok):
        assert exist_ok
        if on_register:
            on_register(mapping, originals, value)
        else:
            mapping[value.template_type] = value

    values = (mapping, register, Template)
    if adapter is janus:
        values += (Template.generate, Template.generate, {}, janus._file(__file__))
    field = '_COMPAT_CLASS' if adapter is audio else '_CLASS'
    with (patch.object(adapter, '_versions', return_value=adapter._VERSIONS),
          patch.object(adapter, '_sdk_identity', return_value={'fixture': True}),
          patch.object(adapter, '_template_api', return_value=values),
          patch.object(adapter, field, None),
          patch.object(janus, '_installed_sources', return_value={
              'attrdict/' + name + '.py': janus._file(__file__)
              for name in ('mapping', 'default', 'merge', 'mixins')}),
          patch.object(janus, 'importlib', SimpleNamespace(import_module=lambda _: SimpleNamespace(__file__=__file__)))):
        yield mapping, originals


SCOPES = {audio: audio.qwen2_audio_processor_inputs, janus: janus.janus_device_allocations}


class RegistryOwnership(unittest.TestCase):
    def test_mutating_register_failure_is_rolled_back(self):
        def fail(mapping, originals, value):
            key = value.template_type
            mapping[key] = value
            if key == list(originals)[-1] and value is not originals[key]:
                raise LookupError('after assignment')

        for adapter, scope in SCOPES.items():
            with self.subTest(adapter=adapter), registry(adapter, fail) as (mapping, originals):
                with self.assertRaisesRegex(LookupError, 'after assignment'):
                    with scope():
                        self.fail('partial replacement reached the caller')
                self.assertTrue(all(mapping[k] is value for k, value in originals.items()))
                self.assertIsNone(adapter._ACTIVE)

    def test_silent_registration_failure_must_not_enter(self):
        for adapter, scope in SCOPES.items():
            with self.subTest(adapter=adapter), registry(adapter, lambda *_: None):
                with self.assertRaises(RuntimeError):
                    with scope():
                        self.fail('an unregistered template ran')
                self.assertIsNone(adapter._ACTIVE)

    def test_cleanup_error_never_hides_primary_or_skips_other_keys(self):
        def fail(mapping, originals, value):
            key = value.template_type
            if key == list(originals)[-1] and value is originals[key]:
                raise OSError('restore unavailable')
            mapping[key] = value

        for adapter, scope in SCOPES.items():
            with self.subTest(adapter=adapter), registry(adapter, fail) as (mapping, originals):
                with self.assertRaisesRegex(KeyError, 'primary'):
                    with scope() as record:
                        raise KeyError('primary')
                self.assertIsNone(adapter._ACTIVE)
                self.assertTrue(record['lease_released'])
                self.assertFalse(record['registry_restored'])
                self.assertIn('restore unavailable', record['restore_error']['message'])
                for key in list(originals)[:-1]:
                    self.assertIs(mapping[key], originals[key])

    def test_last_audio_consumer_can_exit_out_of_order(self):
        with registry(audio) as (mapping, originals):
            earlier, later = SCOPES[audio](), SCOPES[audio]()
            first = earlier.__enter__()
            second = later.__enter__()
            try:
                earlier.__exit__(None, None, None)
                self.assertTrue(first['lease_released'])
                self.assertFalse(first['registry_restored'])
                audio._notify({'caller': 'later'})
                self.assertFalse(first['calls'])
                self.assertEqual(second['calls'], [{'caller': 'later'}])
            finally:
                later.__exit__(None, None, None)
            self.assertTrue(second['registry_restored'])
            self.assertIs(mapping['qwen2_audio'], originals['qwen2_audio'])

    @unittest.skipUnless(hasattr(os, 'fork'), 'POSIX fork required')
    def test_child_drops_inherited_registry_and_aliases_then_can_reenter(self):
        names = ('Mapping', 'MutableMapping', 'Sequence')
        before = {name: getattr(collections, name, None) for name in names}
        for adapter, scope in SCOPES.items():
            with self.subTest(adapter=adapter), registry(adapter) as (mapping, originals):
                with scope() as parent:
                    installed = mapping.copy()
                    pid = os.fork()
                    if not pid:
                        try:
                            self.assertIsNone(adapter._ACTIVE)
                            self.assertTrue(all(mapping[k] is obj for k, obj in originals.items()))
                            self.assertTrue(all(getattr(collections, k, None) is v for k, v in before.items()))
                            with scope() as child:
                                self.assertNotEqual(child['pid'], parent['pid'])
                            self.assertTrue(child['registry_restored'])
                        except BaseException:
                            os._exit(1)
                        os._exit(0)
                    self.assertEqual(os.waitpid(pid, 0)[1], 0)
                    self.assertTrue(all(mapping[k] is obj for k, obj in installed.items()))
                self.assertTrue(parent['registry_restored'])
