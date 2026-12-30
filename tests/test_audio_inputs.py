"""Host input-contract drafts; no Torch/Swift/model imports or qualification.

Root runs these as Host source contracts before the genuine wheel build. Fake
registry tests exercise the public adapter's lifecycle, not actual FW behavior.
Real unchanged collator/processor/cache and full paired App gates remain required.
"""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jittor_ms_swift import audio_inputs as A


def encoded(count=1, **fields):
    value = {'input_ids': [10, 2] + [1] * count + [3, 11]}
    value.update(fields)
    return value


def expand(value, frames):
    return A.expand_audio_inputs(value, frames, audio_id=1, bos_id=2, eos_id=3)


class InputFields(unittest.TestCase):
    def test_zero_audio_is_unchanged(self):
        original = {'input_ids': [10, 11], 'labels': [10, 11]}
        result, event = expand(original, [])
        self.assertIs(result, original)
        self.assertFalse(event['changed'])

    def test_full429_frames_and_original36_to142_length(self):
        original = {'input_ids': [10] * 15 + [2, 1, 3] + [11] * 18}
        result, event = expand(original, [429])
        self.assertEqual(A.audio_token_lengths([429]), [107])
        self.assertEqual([len(original['input_ids']), len(result['input_ids'])], [36, 142])
        self.assertEqual(result['input_ids'].count(1), 107)
        self.assertEqual(result['input_ids'][:16], original['input_ids'][:16])
        self.assertEqual(result['input_ids'][-19:], original['input_ids'][-19:])
        self.assertEqual(event['audio_token_lengths'], [107])

    def test_multiple_and_mixed_already_expanded_audio(self):
        original = {'input_ids': [10, 2] + [1] * 107 + [3, 12, 2, 1, 3, 11]}
        result, event = expand(original, [429, 9])  # second output2
        self.assertEqual(event['audio_token_lengths'], [107, 2])
        self.assertEqual(result['input_ids'].count(1), 109)
        again, second = expand(result, [429, 9])
        self.assertIs(again, result)
        self.assertFalse(second['changed'])

    def test_already_expanded107_is_not_expanded_again(self):
        original = encoded(107)
        result, event = expand(original, [429])
        self.assertIs(result, original)
        self.assertEqual(event['input_tokens_after'], 111)

    def test_training_labels_scales_masks_and_payload_identity(self):
        feature, frame_mask = object(), object()
        original = encoded(
            labels=[-100, -100, -100, -100, 11],
            loss_scale=[0, 0, 0, 0, 1],
            attention_mask=[1] * 5,
            mm_mask=[False, False, True, False, False],
            input_features=feature,
            feature_attention_mask=frame_mask,
        )
        result, _ = expand(original, [9])
        self.assertEqual(result['labels'], [-100] * 5 + [11])
        self.assertEqual(result['loss_scale'], [0] * 5 + [1])
        self.assertEqual(result['attention_mask'], [1] * 6)
        self.assertEqual(result['mm_mask'], [False, False, True, True, False, False])
        self.assertIs(result['input_features'], feature)
        self.assertIs(result['feature_attention_mask'], frame_mask)
        self.assertEqual(len(original['input_ids']), 5)

    def test_left_right_padding_fields_keep_only_existing_pad_positions(self):
        for before, after in [(2, 0), (0, 2)]:
            original = {
                'input_ids': [0] * before + [10, 2, 1, 3, 11] + [0] * after,
                'attention_mask': [0] * before + [1] * 5 + [0] * after,
            }
            result, _ = expand(original, [429])
            self.assertEqual(result['attention_mask'], [0] * before + [1] * 111 + [0] * after)
            self.assertEqual(len(result['input_ids']), len(result['attention_mask']))

    def test_short_zero_token_length_is_canonical_and_idempotent(self):
        self.assertEqual(A.audio_token_lengths([0, 1, 2, 3, 4]), [0, 0, 0, 1, 1])
        result, _ = expand(encoded(), [0])
        self.assertEqual(result['input_ids'], [10, 2, 3, 11])
        again, event = expand(result, [0])
        self.assertIs(again, result)
        self.assertFalse(event['changed'])

    def test_invalid_or_stale_fields_are_rejected(self):
        for frames, value in [
            ([429], encoded(3)),
            ([429, 9], encoded()),
            ([429], encoded(position_ids=[0] * 5)),
            ([429], encoded(labels=[-100])),
            ([429], {'input_ids': [10, 1, 11]}),
            ([429], {'input_ids': [10, 2, 2, 1, 3, 3, 11]}),
        ]:
            with self.assertRaises(ValueError):
                expand(value, frames)
        for length in [-1, True, 1.5]:
            with self.assertRaises(ValueError):
                A.audio_token_lengths([length])


class FakeMask:
    def __init__(self, lengths):
        self.lengths = lengths

    def sum(self, axis):
        if axis != -1:
            raise AssertionError(axis)
        return SimpleNamespace(tolist=lambda: list(self.lengths))


class OriginalTemplate:
    def __init__(self):
        self._version = 'v6'
        self.calls = 0
        self.mode = 'transformers'
        self.processor = SimpleNamespace(
            audio_token='audio',
            audio_bos_token='bos',
            audio_eos_token='eos',
            tokenizer=SimpleNamespace(
                convert_tokens_to_ids=lambda name: {'audio': 1, 'bos': 2, 'eos': 3}[name]
            ),
        )

    def _encode(self, inputs):
        self.calls += 1
        return dict(inputs.encoded)

    def _data_collator(self, batch):
        return batch


class PublicRegistryLifecycle(unittest.TestCase):
    def setUp(self):
        self.original = SimpleNamespace(template_cls=OriginalTemplate, prefix=['original'])
        self.other = object()
        self.mapping = {'qwen2_audio': self.original, 'other': self.other}
        self.register_calls = []

        def register(meta, *, exist_ok):
            self.assertTrue(exist_ok)
            self.register_calls.append(meta)
            self.mapping['qwen2_audio'] = meta

        self.register = register
        self.saved_class = A._COMPAT_CLASS
        self.assertIsNone(A._ACTIVE)
        A._COMPAT_CLASS = None
        self.version = patch.object(A.metadata, 'version', side_effect=lambda name: A._VERSIONS[name])
        self.api = patch.object(
            A, '_template_api', return_value=(self.mapping, self.register, OriginalTemplate)
        )
        self.identity = patch.object(A, '_sdk_identity', return_value={'fixture_only': True})
        self.version.start()
        self.api.start()
        self.identity.start()

    def tearDown(self):
        self.identity.stop()
        self.api.stop()
        self.version.stop()
        self.assertIsNone(A._ACTIVE)
        A._COMPAT_CLASS = self.saved_class

    def test_public_registration_subclass_calls_original_once_and_restores_exact_object(self):
        method = OriginalTemplate._encode
        with A.qwen2_audio_processor_inputs() as record:
            template = self.mapping['qwen2_audio'].template_cls()
            mask = FakeMask([429])
            inputs = SimpleNamespace(
                audios=['original-full.wav'],
                encoded=encoded(input_features=object(), feature_attention_mask=mask),
            )
            result = template._encode(inputs)
            self.assertEqual(template.calls, 1)
            self.assertEqual(result['input_ids'].count(1), 107)
            self.assertIs(type(template)._data_collator, OriginalTemplate._data_collator)
            self.assertIs(OriginalTemplate._encode, method)
            self.assertIn('qwen2-audio-hf4576', template._version)
            self.assertEqual(record['calls'][0]['audio_token_lengths'], [107])
        self.assertIs(self.mapping['qwen2_audio'], self.original)
        self.assertIs(self.mapping['other'], self.other)
        self.assertTrue(record['registry_restored'])

    def test_nested_context_restores_only_after_last_lease(self):
        with A.qwen2_audio_processor_inputs() as outer:
            replacement = self.mapping['qwen2_audio']
            with A.qwen2_audio_processor_inputs() as inner:
                self.assertIs(self.mapping['qwen2_audio'], replacement)
            self.assertTrue(inner['lease_released'])
            self.assertFalse(inner['registry_restored'])
            self.assertIs(self.mapping['qwen2_audio'], replacement)
        self.assertTrue(outer['registry_restored'])
        self.assertIs(self.mapping['qwen2_audio'], self.original)

    def test_exception_restores_original_registration(self):
        with self.assertRaisesRegex(RuntimeError, 'original body'):
            with A.qwen2_audio_processor_inputs():
                raise RuntimeError('original body')
        self.assertIs(self.mapping['qwen2_audio'], self.original)

    def test_no_audio_calls_original_once_without_changing_fields(self):
        with A.qwen2_audio_processor_inputs():
            template = self.mapping['qwen2_audio'].template_cls()
            original = {'input_ids': [10, 11], 'labels': None}
            result = template._encode(SimpleNamespace(audios=[], encoded=original))
            self.assertEqual(template.calls, 1)
            self.assertEqual(result, original)

    def test_foreign_registration_is_not_overwritten_during_error_restore(self):
        foreign = SimpleNamespace(template_cls=object)
        with self.assertRaisesRegex(RuntimeError, 'refusing to overwrite'):
            with A.qwen2_audio_processor_inputs():
                self.mapping['qwen2_audio'] = foreign
        self.assertIs(self.mapping['qwen2_audio'], foreign)

    def test_version_guard_precedes_any_template_registration(self):
        for version in ['4.48.3', '4.58.0']:
            with patch.object(
                A.metadata, 'version', side_effect=lambda name: '4.5.2' if name == 'ms-swift' else version
            ):
                with self.assertRaises(ValueError):
                    with A.qwen2_audio_processor_inputs():
                        pass
        self.assertEqual(self.register_calls, [])

    def test_raw_checkout_module_without_installed_owner_is_rejected(self):
        self.identity.stop()
        try:
            with patch.object(A.metadata, 'packages_distributions', return_value={}):
                with self.assertRaisesRegex(ValueError, 'genuine installed module owner'):
                    with A.qwen2_audio_processor_inputs():
                        pass
        finally:
            self.identity.start()
        self.assertEqual(self.register_calls, [])


if __name__ == '__main__':
    unittest.main()
