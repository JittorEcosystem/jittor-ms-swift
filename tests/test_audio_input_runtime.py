"""Source-isolated tests for the actual runtime selector, without FW imports.

The helper AST comes from tools/runtime_context.py. It is not a reimplementation
of the selector. Enabled fixtures represent context semantics only and do not
qualify a real installed SDK, Swift registry or model.
"""
import ast
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


def actual_scope():
    filename = Path(__file__).resolve().parents[1] / 'tools' / 'runtime_context.py'
    tree = ast.parse(filename.read_text(encoding='utf-8'), filename=str(filename))
    matches = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name == '_audio_input_scope']
    if len(matches) != 1:
        raise AssertionError('Expected exactly one actual runtime selector helper')
    namespace = {'os': os, 'contextmanager': contextmanager}
    exec(compile(ast.Module(body=matches, type_ignores=[]), str(filename), 'exec'), namespace)
    return namespace['_audio_input_scope']


class ExplicitRuntimeSelector(unittest.TestCase):
    def setUp(self):
        self.scope = actual_scope()

    def test_unset_and_zero_do_not_import_or_change_record(self):
        for environment in ({}, {'JITTOR_SWIFT_AUDIO_INPUTS': '0'}):
            record = {'existing': object()}
            original = dict(record)
            with patch.dict(os.environ, environment, clear=True):
                with patch('builtins.__import__', side_effect=AssertionError('Disabled selector attempted import')):
                    with self.scope(record):
                        self.assertEqual(record, original)
            self.assertEqual(record, original)

    def test_disabled_original_body_exception_is_preserved(self):
        record = {}
        with patch.dict(os.environ, {'JITTOR_SWIFT_AUDIO_INPUTS': '0'}, clear=True):
            with patch('builtins.__import__', side_effect=AssertionError('Disabled selector attempted import')):
                with self.assertRaisesRegex(RuntimeError, 'original body'):
                    with self.scope(record):
                        raise RuntimeError('original body')
        self.assertEqual(record, {})

    def test_invalid_value_rejected_before_sdk_import_or_body(self):
        for invalid in ('', 'true', 'yes', '2', '-1', ' 1'):
            record = {}
            with patch.dict(os.environ, {'JITTOR_SWIFT_AUDIO_INPUTS': invalid}, clear=True):
                with patch('builtins.__import__', side_effect=AssertionError('Invalid selector attempted import')):
                    with self.assertRaisesRegex(ValueError, 'JITTOR_SWIFT_AUDIO_INPUTS'):
                        with self.scope(record):
                            self.fail('Invalid selector entered original body')
            self.assertEqual(record, {})

    def enabled_fixture(self, events, frontend):
        parent, module = ModuleType('jittor_ms_swift'), ModuleType('jittor_ms_swift.audio_inputs')
        parent.__path__ = []
        @contextmanager
        def original_context():
            events.append('enter')
            try:
                yield frontend
            finally:
                frontend['registry_restored'] = True
                events.append('restore')
        module.qwen2_audio_processor_inputs = original_context
        return patch.dict(sys.modules, {'jittor_ms_swift': parent,
                                       'jittor_ms_swift.audio_inputs': module})

    def test_enabled_record_contains_selector_and_same_context_record(self):
        events, frontend, record = [], {'installed_adapter': {'fixture_only': True}}, {}
        with self.enabled_fixture(events, frontend):
            with patch.dict(os.environ, {'JITTOR_SWIFT_AUDIO_INPUTS': '1'}, clear=True):
                with self.scope(record):
                    events.append('body')
                    self.assertIs(record['audio_token_frontend'], frontend)
                    self.assertEqual(frontend['selector'],
                                     {'environment': 'JITTOR_SWIFT_AUDIO_INPUTS', 'value': '1'})
                    self.assertEqual(frontend['module'], 'jittor_ms_swift.audio_inputs')
        self.assertEqual(events, ['enter', 'body', 'restore'])
        self.assertTrue(frontend['registry_restored'])

    def test_enabled_body_exception_runs_original_context_restore(self):
        events, frontend, record = [], {'installed_adapter': {'fixture_only': True}}, {}
        with self.enabled_fixture(events, frontend):
            with patch.dict(os.environ, {'JITTOR_SWIFT_AUDIO_INPUTS': '1'}, clear=True):
                with self.assertRaisesRegex(RuntimeError, 'original body'):
                    with self.scope(record):
                        raise RuntimeError('original body')
        self.assertEqual(events, ['enter', 'restore'])
        self.assertTrue(record['audio_token_frontend']['registry_restored'])


if __name__ == '__main__':
    unittest.main()
