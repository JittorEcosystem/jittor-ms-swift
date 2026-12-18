"""Opt-in, test-local MiMo and ChatGLM4 output projection precision experiment."""
import hashlib
import json
import os
from pathlib import Path

import pytest

NODE = 'tests/test_align/test_template/test_llm.py::test_mimo'
SOURCE = '10c39e48c2390a1ccf919d66428d003d40df83ed6322608684f119a1e07d7030'


GLM_NODE = 'tests/test_align/test_template/test_llm.py::test_chatglm4'
GLM_SOURCE = 'cb7b04f1ba3026677a714807da539a0abe6437203eb95e1ebd3aeda0ec634a36'


def _ranking(scores):
    import numpy as np
    assert scores.ndim == 1 and scores.dtype == np.float32 and np.isfinite(scores).all()
    first = int(scores.argmax())
    others = scores.copy()
    others[first] = -np.inf
    second = int(others.argmax())
    return dict(top=[first, second], scores=[float(scores[first]), float(scores[second])],
                gap=float(scores[first] - scores[second]))


@pytest.fixture(autouse=True)
def output_projection(request, monkeypatch):
    glm = request.node.nodeid == GLM_NODE
    prefix = 'CHATGLM4' if glm else 'MIMO7B'
    report_var = 'CHATGLM4_FP32_REPORT' if glm else 'MIMO_FP32_REPORT'
    if request.node.nodeid not in (NODE, GLM_NODE) or report_var not in os.environ:
        yield
        return
    import torch
    from swift.infer_engine import TransformersEngine

    filename = 'modeling_chatglm.py' if glm else 'modeling_mimo.py'
    source = Path(os.environ[f'E_{prefix}_JITTOR_MODEL_DIR']) / filename
    expected = GLM_SOURCE if glm else SOURCE
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
    assert torch.cuda.device_count() == 1
    report = Path(os.environ[report_var])
    assert not report.exists()
    original = TransformersEngine.__init__
    stats = dict(step=os.environ['SLURM_JOB_ID'] + '.' + os.environ['SLURM_STEP_ID'],
                 source=expected, calls=0, samples={})

    def initialize(engine, *args, **kwargs):
        original(engine, *args, **kwargs)
        model = engine.model
        if glm:
            assert type(model).__name__ == 'ChatGLMForConditionalGeneration'
            head = model.transformer.output_layer
        else:
            assert type(model).__name__ == 'MiMoForCausalLM'
            head = model.lm_head
        assert head.bias is None and head.weight.is_cuda
        assert head.weight.dtype == torch.bfloat16 and head.weight.shape[-1] == 4096
        with torch.no_grad():
            weight = head.weight.float().contiguous()
        assert weight.dtype == torch.float32 and weight.is_cuda

        def project(hidden):
            assert hidden.is_cuda
            scores = torch.nn.functional.linear(hidden.float(), weight)
            assert scores.dtype == torch.float32 and scores.is_cuda
            stats['calls'] += 1
            i = stats['calls']
            if glm or i % 128 in (1, 104, 105, 106):
                data = scores.detach().reshape(-1, scores.shape[-1])[-1].cpu().numpy()
                stats['samples'][str(i)] = _ranking(data)
                report.write_text(json.dumps(stats) + '\n')
            return scores

        monkeypatch.setattr(head, 'forward', project)

    monkeypatch.setattr(TransformersEngine, '__init__', initialize)
    try:
        yield
    finally:
        report.write_text(json.dumps(stats) + '\n')
    assert stats['calls'] > 0
