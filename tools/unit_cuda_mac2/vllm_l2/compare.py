"""Audit two full-vocabulary traces. This report does not confer acceptance."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

MARKERS = {
    'test_glm4v': 'GLM 284a370bfd9319e2f9d37cd2503e9253ed04a3ad176de72d2b9d50c9fad5f3f8',
    'test_qwen2_5_omni': 'Omni 4a1270d1f2e82792aba5798b24803605d61fa1690496d3f767b90352de02223b',
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def trace(path, candidate):
    end = json.loads((path / 'l2-end.json').read_text())
    rows = [json.loads(line) for line in (path / 'tokens.jsonl').read_text().splitlines()]
    text = json.loads((path / 'l2-response.json').read_text())
    check(isinstance(text, str) and text.strip(), 'empty response')
    check(len(rows) == end['l2_rows'] == len(list(path.glob('score-*.npy')))
          and 0 < len(rows) <= 64 and len({r['pid'] for r in rows}) == 1, 'incomplete trace')
    if candidate:
        check(end['fallback'] == 0, 'driver fallback')
    if end['node'] == 'test_qwen2_audio':
        side = 'candidate' if candidate else 'native'
        data = (path.parent / (side + '.json')).read_bytes()
        check(hashlib.sha256(data).hexdigest() ==
              '4f9362e8bcf91700127da3b8e493363619bc994817433d7613699bb072f0ef23', 'audio input digest')
        check('PASS direct resample' in (path.parent / (side + '-request.log')).read_text(),
              'missing 16 kHz preflight')
        check(json.loads(data)['expanded'] == 82, 'expanded audio prompt')
    elif candidate:
        marker = 'L2 input ' + MARKERS[end['node']]
        check(marker in (path / 'raw.log').read_text(errors='replace'), 'missing resize digest')
    arrays = []
    for i, r in enumerate(rows):
        a = np.load(path / f'score-{i:02}.npy', allow_pickle=False)
        check(a.dtype == np.float32 and a.ndim == 2 and a.shape[0] == 1
              and a.shape[1] > 10000 and list(a.shape) == r['shape'], 'shape or type')
        check(r['step'] == i and 0 <= r['token'] < a.size, 'sample metadata')
        check(r['device'].split(':')[0] == 'cuda', 'device')
        if candidate:
            check(r['fallback'] == 0, 'worker fallback')
        check(hashlib.sha256(a).hexdigest() == r['digest'], 'digest')
        check(r['finite'] == a.size and np.isfinite(a).all(), 'nonfinite')
        arrays.append(a)
    return end, rows, text, arrays


def compare(native, candidate):
    n, nr, nt, na = trace(native, False)
    c, cr, ct, ca = trace(candidate, True)
    check((n['node'], n['source']) == (c['node'], c['source']), 'different source')
    rows = []
    first = None
    for i, (a, b) in enumerate(zip(na, ca)):
        check(a.shape == b.shape and nr[i]['dtype'] == cr[i]['dtype'], 'logit metadata')
        ref = a.astype(np.float64)
        diff = np.abs(b - ref)
        same = nr[i]['token'] == cr[i]['token']
        rows.append(dict(step=i, size=a.size, max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                         outside_001=int((diff > .01 + .01 * np.abs(ref)).sum()),
                         argmax_equal=bool(a.argmax() == b.argmax()), token_equal=same))
        if not same:
            first = i
            break
    if first is None and len(nr) != len(cr):
        first = len(rows)
    return dict(node=n['node'], source=n['source'], lengths=[len(nr), len(cr)],
                text_equal=nt == ct, first_token_difference=first, comparable_steps=len(rows),
                elements=sum(r['size'] for r in rows), max_abs=max(r['max_abs'] for r in rows),
                outside_001=sum(r['outside_001'] for r in rows),
                first_outside_001=next((r['step'] for r in rows if r['outside_001']), None),
                rows=rows)


if __name__ == '__main__':
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
