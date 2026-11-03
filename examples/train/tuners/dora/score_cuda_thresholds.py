"""Apply the predeclared CUDA-15 floating-array threshold to a completed audit."""
import json
import math
import os
from pathlib import Path

import numpy as np


ROOT = Path(os.environ['CUDA15_ROOT'])
NATIVE = ROOT / 'native' / 'evidence' / 'rank0'
CANDIDATE = ROOT / 'candidate' / 'evidence' / 'rank0'
ATOL = 0.002
RTOL = 0.01


def arrays(path):
    with np.load(path, allow_pickle=False) as values:
        return {key: np.array(values[key]) for key in values.files}


def load_optimizer(side, step):
    folder = ROOT / side / 'evidence' / 'rank0'
    result = json.loads((folder / f'optimizer-scalars-step{step}.json').read_text())
    result.update(arrays(folder / f'optimizer-values-step{step}.npz'))
    return result


def compare(name, left, right):
    if set(left) != set(right):
        raise AssertionError(f'{name}: keys differ')
    scale = max((float(np.max(np.abs(v))) for v in left.values()
                 if isinstance(v, np.ndarray) and v.size and np.issubdtype(v.dtype, np.number)),
                default=0.0)
    worst = 0.0
    failures = []
    for key in sorted(left):
        x, y = left[key], right[key]
        if key.endswith('::step'):
            def step_value(value):
                if isinstance(value, np.ndarray) and value.shape == ():
                    value = value.item()
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    return float(value)
                raise AssertionError(f'{name}:{key}: invalid optimizer step')
            if step_value(x) != step_value(y):
                failures.append((name, key, math.inf, math.inf))
            continue
        if isinstance(x, np.ndarray) != isinstance(y, np.ndarray):
            raise AssertionError(f'{name}:{key}: representation differs')
        if isinstance(x, np.ndarray):
            if x.shape != y.shape or x.dtype != y.dtype:
                raise AssertionError(f'{name}:{key}: metadata differs')
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise AssertionError(f'{name}:{key}: non-finite value')
            if x.dtype.kind in 'biu':
                if not np.array_equal(x, y):
                    failures.append((name, key, math.inf, math.inf))
                continue
            if not x.size:
                continue
            error = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64))))
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if not (math.isfinite(float(x)) and math.isfinite(float(y))):
                raise AssertionError(f'{name}:{key}: non-finite scalar')
            error = abs(float(x) - float(y))
        else:
            raise AssertionError(f'{name}:{key}: unsupported type {type(x).__name__}')
        worst = max(worst, error)
        relative = error / scale if scale else (0.0 if error == 0 else math.inf)
        if not (error <= ATOL or relative <= RTOL):
            failures.append((name, key, error, relative))
    return scale, worst, failures


def main():
    artifacts = []
    for kind in ('preclip-gradient', 'gradient', 'pre', 'post', 'forward-values'):
        for step in range(8):
            rel = f'{kind}-step{step}.npz'
            artifacts.append((rel, arrays(NATIVE / rel), arrays(CANDIDATE / rel)))
    for step in range(8):
        artifacts.append((f'optimizer-values-step{step}.npz',
                          load_optimizer('native', step), load_optimizer('candidate', step)))
    for rel in ('final-step8.npz', 'frozen-final-step8.npz'):
        artifacts.append((rel, arrays(NATIVE / rel), arrays(CANDIDATE / rel)))

    lines = [f'Frozen rule: error <= {ATOL} OR error/global_reference_scale <= {RTOL};',
             'global_reference_scale is max(abs(native arrays)) within each artifact.']
    all_failures = []
    for name, left, right in artifacts:
        scale, worst, failures = compare(name, left, right)
        lines.append(f'{name}: scale={scale:.9g} max_abs={worst:.9g} '
                     f'fields={len(left)} failed_fields={len(failures)}')
        all_failures.extend(failures)
    lines.append(f'overall={"PASS" if not all_failures else "FAIL"} '
                 f'artifacts={len(artifacts)} failed_fields={len(all_failures)}')
    for name, key, error, relative in all_failures[:40]:
        lines.append(f'FAIL {name}:{key} abs={error:.9g} relative={relative:.9g}')
    output = ROOT / 'threshold-score.txt'
    output.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    if all_failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
