"""Synthetic trace regression, no CUDA inference."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compare import compare, MARKERS


def emit(path, tokens, delta=0):
    node = 'test_glm4v'
    (path / 'raw.log').write_text('L2 input ' + MARKERS[node])
    (path / 'l2-response.json').write_text(json.dumps(str(tokens)))
    (path / 'l2-end.json').write_text(json.dumps(dict(node=node, source='fixture',
                                                       fallback=0, l2_rows=len(tokens))))
    with (path / 'tokens.jsonl').open('w') as f:
        for i, token in enumerate(tokens):
            a = np.zeros((1, 10001), np.float32)
            a[0, 0] = delta * i
            np.save(path / f'score-{i:02}.npy', a)
            print(json.dumps(dict(step=i, token=token, shape=list(a.shape), pid=1, dtype='float32',
                                  device='cuda:0', digest=hashlib.sha256(a).hexdigest(),
                                  finite=a.size, fallback=0)), file=f)


with TemporaryDirectory() as d:
    n, c = Path(d, 'native'), Path(d, 'candidate')
    n.mkdir()
    c.mkdir()
    emit(n, [1, 2, 3])
    emit(c, [1, 2])
    assert compare(n, c)['first_token_difference'] == 2
    emit(c, [1, 2, 3])
    report = compare(n, c)
    assert report['elements'] == 30003 and report['max_abs'] == 0 and report['text_equal']
    emit(c, [1, 4, 5], .02)
    report = compare(n, c)
    assert report['first_token_difference'] == report['first_outside_001'] == 1
    assert report['comparable_steps'] == 2 and report['outside_001'] == 1
    np.save(c / 'score-02.npy', np.ones((1, 10001), np.float32))
    try:
        compare(n, c)
    except ValueError as e:
        assert str(e) == 'digest'
    else:
        raise AssertionError('missed corruption after divergence')
    print('PASS length, identity, divergent prefix, corrupt tail')
