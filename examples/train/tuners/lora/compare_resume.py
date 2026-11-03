"""Compare complete measured LoRA states; no model execution or repair."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def structural_differences(left, right, path='', allow_static=False):
    """Compare JSON state exactly, admitting only known equivalent API metadata.

    Torch's AdamW serializes its decoupled-weight-decay implementation flag;
    the Jittor-owned AdamW exposes the algorithm as its class and omits that
    constructor flag. Transformers releases also differ on default-false
    scheduler fields. Keep those differences explicit and bounded.
    """
    if isinstance(left, dict) and isinstance(right, dict):
        result = []
        for key in sorted(left.keys() | right.keys()):
            child = path + '/' + key
            if key not in left or key not in right:
                value = left.get(key, right.get(key))
                static_value = re.fullmatch(
                    r'(?:forward|update)/(?:optimizer/param_groups/\d+/decoupled_weight_decay|'
                    r'scheduler/(?:verbose|_is_initial))', child)
                equivalent = allow_static and static_value and (
                    (child.endswith('/decoupled_weight_decay') and value is True)
                    or (child.endswith(('/verbose', '/_is_initial')) and value is False))
                if equivalent:
                    result.append({'path': child, 'single_backend_value': value})
                else:
                    result.append({'path': child, 'left': left.get(key, '<absent>'),
                                   'right': right.get(key, '<absent>')})
            else:
                result.extend(structural_differences(left[key], right[key], child, allow_static))
        return result
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [{'path': path, 'left_length': len(left), 'right_length': len(right)}]
        return [d for i, (a, b) in enumerate(zip(left, right))
                for d in structural_differences(a, b, path + '/' + str(i), allow_static)]
    return [] if left == right else [{'path': path, 'left': left, 'right': right}]


def array_difference(key, left, right, atol, rtol):
    """Apply the declared numeric, RNG/input exactness and gradient-mask gates."""
    if left.shape != right.shape or left.dtype != right.dtype:
        return ['shape/dtype mismatch']
    if left.dtype.kind in 'fc' and (not np.isfinite(left).all() or not np.isfinite(right).all()):
        return ['nonfinite']
    exact = left.dtype.kind not in 'fc' or '/rng/' in key or '/inputs/' in key
    result = []
    if not (np.array_equal(left, right) if exact else np.allclose(left, right, atol=atol, rtol=rtol)):
        result.append('numerical mismatch')
    if '/grad' in key or key.startswith('grad/'):
        if not np.array_equal(left == 0, right == 0):
            result.append('zero-gradient mask mismatch')
    return result


def compare(left, right, prefixes, atol, rtol, rng=True, allow_static=False):
    a = json.loads((left / 'measurement.json').read_text())
    b = json.loads((right / 'measurement.json').read_text())
    issues, count, worst, accepted_metadata = [], 0, 0., []
    with np.load(left / 'measurement.npz') as x, np.load(right / 'measurement.npz') as y:
        keys = lambda z: {k for k in z.files if any(k.startswith(p) for p in prefixes)
                          and (rng or '/rng/' not in k)}
        if keys(x) != keys(y):
            issues.append('Array inventory differs')
        for k in sorted(keys(x) & keys(y)):
            v, w = x[k], y[k]
            count += 1
            issues.extend(k + ': ' + mismatch for mismatch in array_difference(k, v, w, atol, rtol))
            if v.size and v.dtype.kind in 'fc':
                worst = max(worst, float(np.max(np.abs(v - w))))
    # Compare the complete selected event inventory symmetrically before
    # matching event payloads. Arrays alone must not hide missing/duplicate
    # trace records.
    selected_steps = {p.split('/')[1] for p in prefixes}
    left_events = [event for event in a['trace'] if str(event['step']) in selected_steps]
    right_events = [event for event in b['trace'] if str(event['step']) in selected_steps]
    event_key = lambda event: (event['event'], str(event['step']))
    left_keys = [event_key(event) for event in left_events]
    right_keys = [event_key(event) for event in right_events]
    if Counter(left_keys) != Counter(right_keys):
        issues.append('Event inventory differs: left=' + str(sorted(Counter(left_keys).items()))
                      + ', right=' + str(sorted(Counter(right_keys).items())))
    for side, keys in [('left', left_keys), ('right', right_keys)]:
        duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
        if duplicates:
            issues.append('Duplicate selected event keys on ' + side + ': ' + str(duplicates))
    left_by_key = {event_key(event): event for event in left_events}
    right_by_key = {event_key(event): event for event in right_events}
    for key in sorted(set(left_keys) & set(right_keys)):
        if left_keys.count(key) != 1 or right_keys.count(key) != 1:
            continue
        av, bv = dict(left_by_key[key]), dict(right_by_key[key])
        if not rng:
            av.pop('rng', None)
            bv.pop('rng', None)
        differences = structural_differences(av, bv, key[0], allow_static=allow_static)
        unsupported = [d for d in differences if 'single_backend_value' not in d]
        if unsupported:
            issues.append('Event structure/scalar state mismatch: ' + key[0] + ': ' + str(unsupported))
        accepted_metadata.extend(d for d in differences if 'single_backend_value' in d)
    if not count:
        issues.append('No arrays compared')
    return dict(passed=not issues, arrays_compared=count, max_abs_error=worst, issues=issues,
                accepted_static_metadata_differences=accepted_metadata,
                atol=atol, rtol=rtol, rng_compared=rng,
                static_metadata_compatibility=allow_static)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('state', type=Path)
    a = p.parse_args()
    results = {}
    p3 = ['pre/3/', 'output/3/', 'grad/3/', 'update/3/']
    for backend in ['torch', 'jittor']:
        root = a.state / backend
        meta = json.loads((root / 'continuous/measurement.json').read_text())
        frozen_issues, unchanged_trainable = [], []
        with np.load(root / 'continuous/measurement.npz') as values:
            for name in meta['identity']['frozen']:
                if not np.array_equal(values['pre/1/parameters/' + name], values['update/3/parameters/' + name]):
                    frozen_issues.append(name)
            for name in meta['identity']['trainable']:
                if np.array_equal(values['pre/1/parameters/' + name], values['update/3/parameters/' + name]):
                    unchanged_trainable.append(name)
        results[backend + '_parameter_scope'] = dict(passed=not frozen_issues and not unchanged_trainable,
            changed_frozen=frozen_issues, unchanged_trainable=unchanged_trainable)
        ids = [json.loads((root / x / 'measurement.json').read_text())['identity']['pid']
               for x in ['continuous', 'split', 'resume']]
        results[backend + '_fresh_processes'] = dict(passed=len(set(ids)) == 3, pids=ids)
        resumed = json.loads((root / 'resume/measurement.json').read_text())['identity']
        changed = resumed.get('resume_rng_perturbation', {})
        results[backend + '_rng_perturbation'] = dict(passed=set(changed) == {'python', 'numpy', 'cpu', 'cuda'}
            and all(changed.values()), changed=changed)
        results[backend + '_first_two_steps'] = compare(root / 'continuous', root / 'split',
            [f'{name}/{step}/' for step in [1, 2] for name in ['pre', 'output', 'grad', 'update']], 0., 0.)
        results[backend + '_resume_third_step'] = compare(root / 'continuous', root / 'resume', p3, 0., 0.)
        checkpoint = root / 'split/trainer/checkpoint-2'
        required = ['adapter_config.json', 'adapter_model.safetensors', 'optimizer.pt',
                    'scheduler.pt', 'rng_state.pth', 'trainer_state.json']
        results[backend + '_checkpoint_files'] = dict(passed=all((checkpoint / n).is_file() for n in required),
                                                      required=required)
    results['cross_runtime_all_steps'] = compare(a.state / 'torch/continuous', a.state / 'jittor/continuous',
        [f'{name}/{step}/' for step in [1, 2, 3] for name in ['pre', 'output', 'grad', 'update']],
        3e-4, 3e-3, rng=False, allow_static=True)
    result = dict(passed=all(v['passed'] for v in results.values()), checks=results,
                  scope='tiny Llama FP32 q_proj/v_proj rank-4 LoRA; public Swift Trainer; CUDA only')
    (a.state / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
