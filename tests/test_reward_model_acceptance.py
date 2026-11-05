"""Focused contract tests for the CUDA-18 reward inference example.

These tests exercise the repository example's result and receipt contracts
with deterministic doubles. They do not replace the pinned upstream Swift
tests or claim model/accelerator integration coverage.
"""

import importlib.util
import hashlib
import json
import math
import os
import runpy
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / 'examples/infer/demo_reward_model.py'
CLIENT = ROOT / 'examples/deploy/reward_model/client.py'


def _load_demo():
    spec = importlib.util.spec_from_file_location('cuda18_demo_reward_model', DEMO)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _response(score):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=str(score)))])


class RewardModelAcceptanceTest(unittest.TestCase):

    @unittest.skipUnless(
        os.environ.get('CUDA18_RUN_151817'),
        'requires preserved CUDA-18 job 151817 outputs; set CUDA18_RUN_151817 to their directory')
    def test_saved_cuda18_model_http_outputs_match_recorded_acceptance(self):
        run_dir = Path(os.environ['CUDA18_RUN_151817'])
        expected_hashes = {
            'candidate.json': '3bee14fc2f59193e45a1f428db5b79c8be3d1bb3e4dc25da2fadc682caec385d',
            'oracle.json': 'b7cc1490be9d8e2191e4db70093e731f1f49247ed5a5453d752f8d4b7d2a99c2',
            'client.json': '6f43f3c73717644fb0cf1a40db1fcccd71081e683c1514d3814209c3a68f713d',
            'server-runtime.json': 'b9989b7aa16c6aaca383598fee872c06ea35f950376f837a762cd26d031b3b28',
            'comparison.json': '51f9659042fc86f02b97ada0bf2e0a5cbfb0f625f24cd2e106fbdbe0e42cea45',
        }
        records = {}
        for name, expected_hash in expected_hashes.items():
            payload = (run_dir / name).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), expected_hash, name)
            records[name] = json.loads(payload)

        candidate = records['candidate.json']
        oracle = records['oracle.json']
        client = records['client.json']
        server = records['server-runtime.json']
        comparison = records['comparison.json']
        self.assertEqual(candidate['job_id'], '151817')
        self.assertEqual(oracle['job_id'], '151817')
        self.assertEqual(server['job_id'], '151817')
        self.assertEqual(candidate['hardware'], 'NVIDIA GeForce RTX 4090')
        self.assertEqual(candidate['model'], oracle['model'])
        self.assertEqual(candidate['messages'], oracle['messages'])
        self.assertEqual(candidate['parameter_count'], oracle['parameter_count'])
        self.assertEqual(candidate['parameter_dtypes'], oracle['parameter_dtypes'])
        self.assertTrue(candidate['all_parameters_on_cuda'])
        self.assertEqual(candidate['fallback_before'], 0)
        self.assertEqual(candidate['fallback_after'], 0)
        self.assertEqual(server['fallback_before'], 0)
        self.assertEqual(server['fallback_after'], 0)
        self.assertTrue(math.isfinite(candidate['score']))
        self.assertTrue(math.isfinite(oracle['score']))
        self.assertTrue(math.isfinite(client['score']))
        self.assertLessEqual(
            abs(oracle['score'] - candidate['score']), 0.005 + 0.005 * abs(oracle['score']))
        self.assertLessEqual(abs(client['score'] - candidate['score']), 1e-5 + 1e-5 * abs(candidate['score']))
        self.assertEqual(client['choice_count'], 1)
        self.assertEqual(comparison['status'], 'pass')
        self.assertTrue(all(comparison['checks'].values()))

    def test_direct_reward_example_records_finite_cuda_score(self):
        class FakeVar:
            dtype = 'torch.float16'

            def location(self):
                return 'device'

            def numel(self):
                return 17

        for score in ('0.48905426263809204', '-0.25'):
            with self.subTest(score=score), tempfile.TemporaryDirectory() as temp_dir:
                class FakeEngine:
                    model = SimpleNamespace(named_parameters=lambda: [('score.weight', FakeVar())])

                    def __init__(self, *args, **kwargs):
                        pass

                    def infer(self, requests):
                        self_test.assertEqual(len(requests), 1)
                        return [_response(score)]

                self_test = self
                swift = types.ModuleType('swift')
                swift.InferRequest = lambda **kwargs: SimpleNamespace(**kwargs)
                swift.TransformersEngine = FakeEngine

                torch = types.ModuleType('torch')
                torch.__version__ = 'test-double'
                torch.float16 = 'torch.float16'
                torch.cuda = SimpleNamespace(synchronize=lambda: None, get_device_name=lambda: 'test GPU')

                fake_jt = SimpleNamespace(
                    Var=FakeVar,
                    core=SimpleNamespace(backend_fallback_count=lambda: 0),
                    sync_all=lambda: None,
                )
                output = Path(temp_dir) / 'direct.json'
                with patch.dict(sys.modules, {'swift': swift, 'torch': torch}):
                    _load_demo().run(SimpleNamespace(
                        output_json=str(output), smoke=True, backend='jittor', model='/local/model'), jt=fake_jt)

                record = json.loads(output.read_text())
                self.assertEqual(record['score'], float(score))
                self.assertTrue(record['all_parameters_on_cuda'])
                self.assertEqual(record['parameter_count'], 17)
                self.assertEqual(record['fallback_before'], 0)
                self.assertEqual(record['fallback_after'], 0)

    def test_reward_http_client_requires_one_finite_score(self):
        @dataclass
        class Usage:
            prompt_tokens: int = 39
            completion_tokens: int = 1
            total_tokens: int = 40

        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='0.48905426263809204'))],
            usage=Usage(),
            model='internlm2-1_8b-reward',
        )

        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            @property
            def models(self):
                return ['internlm2-1_8b-reward']

            def infer(self, requests, *, model):
                self_test.assertEqual(model, 'internlm2-1_8b-reward')
                self_test.assertEqual(len(requests), 1)
                return [response]

        self_test = self
        swift = types.ModuleType('swift')
        swift.__path__ = []
        infer_engine = types.ModuleType('swift.infer_engine')
        infer_engine.InferClient = FakeClient
        infer_engine.InferRequest = lambda **kwargs: SimpleNamespace(**kwargs)

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / 'http-client.json'
            with patch.dict(sys.modules, {'swift': swift, 'swift.infer_engine': infer_engine}), \
                    patch.object(sys, 'argv', [str(CLIENT), '--output-json', str(output)]):
                runpy.run_path(str(CLIENT), run_name='__main__')

            record = json.loads(output.read_text())
            self.assertAlmostEqual(record['score'], 0.48905426263809204)
            self.assertEqual(record['choice_count'], 1)
            self.assertTrue(record['models'])
            self.assertEqual(record['usage']['total_tokens'], 40)


if __name__ == '__main__':
    unittest.main()
