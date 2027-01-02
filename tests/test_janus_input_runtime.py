"""Actual selector AST, stdlib fixtures only; never import a tensor library."""

import ast
from contextlib import contextmanager
import os
from pathlib import Path
import unittest
from unittest.mock import patch


def scope():
    path = Path(__file__).resolve().parents[1] / 'tools/runtime_context.py'
    [node] = [
        n
        for n in ast.parse(path.read_bytes()).body
        if isinstance(n, ast.FunctionDef) and n.name == '_janus_device_scope'
    ]
    namespace = {'os': os, 'contextmanager': contextmanager}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['_janus_device_scope']


class JanusRuntimeSelector(unittest.TestCase):
    def test_unset_or_zero_does_not_import_or_touch_record(self):
        for env in ({}, {'JITTOR_SWIFT_JANUS_DEVICE_ALLOCATIONS': '0'}):
            record = {'sentinel': object()}
            before = dict(record)
            selected = scope()
            with patch.dict(os.environ, env, clear=True):
                with patch(
                    'builtins.__import__', side_effect=AssertionError('Disabled scope attempted import')
                ):
                    with selected(record, 'cpu'):
                        self.assertEqual(record, before)
            self.assertEqual(record, before)

    def test_invalid_selector_rejected_before_import_or_body(self):
        selected = scope()
        for value in ('', 'true', '2', ' 1'):
            with patch.dict(os.environ, {'JITTOR_SWIFT_JANUS_DEVICE_ALLOCATIONS': value}, clear=True):
                with patch(
                    'builtins.__import__', side_effect=AssertionError('Invalid scope attempted import')
                ):
                    with self.assertRaisesRegex(ValueError, 'JITTOR_SWIFT_JANUS_DEVICE_ALLOCATIONS'):
                        with selected({}, 'cpu'):
                            self.fail('Invalid selector entered body')

    def test_non_CPU_is_rejected_before_SDK_import(self):
        selected = scope()
        with patch.dict(os.environ, {'JITTOR_SWIFT_JANUS_DEVICE_ALLOCATIONS': '1'}, clear=True):
            with patch(
                'builtins.__import__', side_effect=AssertionError('Unsupported device attempted import')
            ):
                with self.assertRaisesRegex(ValueError, 'CPU'):
                    with selected({}, 'ascend'):
                        self.fail('Unsupported device entered body')


if __name__ == '__main__':
    unittest.main()
