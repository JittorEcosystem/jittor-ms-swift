"""Compare one public Swift NEFTune three-step CUDA trace."""
import argparse
import json
from pathlib import Path

import numpy as np

ATOL = 3e-4
RTOL = 3e-3


def load(path):
    path = Path(path)
    meta = json.loads((path / 'measurement.json').read_text())
    archive = np.load(path / 'measurement.npz', allow_pickle=False)
    return meta, archive


def tensor_compare(a, b):
    if a.shape != b.shape:
        return {'shape_equal': False, 'shape_a': list(a.shape), 'shape_b': list(b.shape), 'pass': False}
    if a.dtype.kind in 'iu' or b.dtype.kind in 'iu' or a.dtype.kind == 'b' or b.dtype.kind == 'b':
        equal = bool(np.array_equal(a, b))
        return {'shape_equal': True, 'dtype_a': str(a.dtype), 'dtype_b': str(b.dtype),
                'max_abs': 0.0 if equal else None, 'max_scaled_error': 0.0 if equal else None,
                'pass': equal}
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    denom = ATOL + RTOL * np.abs(a.astype(np.float64))
    scaled = d / denom
    return {'shape_equal': True, 'dtype_a': str(a.dtype), 'dtype_b': str(b.dtype),
            'numel': int(a.size), 'max_abs': float(d.max(initial=0)),
            'max_relative': float((d / np.maximum(np.abs(a.astype(np.float64)), 1e-30)).max(initial=0)),
            'max_scaled_error': float(scaled.max(initial=0)),
            'pass': bool(np.isfinite(d).all() and scaled.max(initial=0) <= 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--oracle', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    cm, ca = load(args.candidate)
    om, oa = load(args.oracle)
    result = {'atol': ATOL, 'rtol': RTOL, 'candidate': str(args.candidate), 'oracle': str(args.oracle),
              'model_file_sha256_equal': cm['model_file_sha256'] == om['model_file_sha256'],
              'dataset_sha256_equal': cm['dataset_sha256'] == om['dataset_sha256'],
              'noise_count_candidate': cm['noise_count'], 'noise_count_oracle': om['noise_count'],
              'training_steps_candidate': cm['train_end_global_step'],
              'training_steps_oracle': om['train_end_global_step'], 'comparisons': {}, 'passed': True}
    checks = result['comparisons']
    checks['initial_trainable_names_equal'] = cm['trainable_names'] == om['trainable_names']
    if not checks['initial_trainable_names_equal']:
        raise AssertionError('candidate/oracle trainable parameter name order differs')
    checks['observed_training_batches_equal'] = cm['batches'] == om['batches']
    checks['candidate_strict_fallback_zero'] = cm.get('fallback_start') == cm.get('fallback_end')
    if not checks['observed_training_batches_equal']:
        raise AssertionError('actual embedding input token IDs differ across runtimes')
    if not checks['candidate_strict_fallback_zero']:
        raise AssertionError('candidate fallback counter changed')
    if not result['model_file_sha256_equal'] or not result['dataset_sha256_equal']:
        raise AssertionError('source model or dataset content differs')
    if cm['noise_count'] != 3 or om['noise_count'] != 3:
        raise AssertionError('expected exactly three captured/replayed training noise tensors')
    if cm['train_end_global_step'] != 3 or om['train_end_global_step'] != 3:
        raise AssertionError('expected exactly three optimizer updates on both runtimes')

    ckeys, okeys = set(ca.files), set(oa.files)
    if ckeys != okeys:
        missing = sorted(ckeys - okeys)[:30]
        extra = sorted(okeys - ckeys)[:30]
        raise AssertionError(f'oracle/candidate measured tensor keys differ; oracle missing={missing}, candidate missing={extra}')
    centries, oentries = cm['entries'], om['entries']
    if set(centries) != set(oentries):
        raise AssertionError('oracle/candidate gradient/state measurement inventories differ')
    none_mismatches = [key for key in centries if (centries[key] is None) != (oentries[key] is None)]
    if none_mismatches:
        raise AssertionError('oracle/candidate None gradient/state masks differ: ' + ', '.join(none_mismatches[:20]))
    for key in sorted(ckeys):
        check = tensor_compare(ca[key], oa[key])
        checks[key] = check
        if not check['pass']:
            result['passed'] = False
    for i in range(len(cm['trainable_names'])):
        key = f'initial/{i}'
        exact = bool(np.array_equal(ca[key], oa[key]))
        checks[f'initial_exact/{i}'] = {'exact': exact, 'pass': exact}
        if not exact:
            result['passed'] = False
    for step in range(1, 4):
        for i in range(len(cm['trainable_names'])):
            grad = f'grad/{step}/{i}'
            if centries.get(grad) is not None:
                required = {f'optim/{step}/{i}/step', f'optim/{step}/{i}/exp_avg',
                            f'optim/{step}/{i}/exp_avg_sq'}
                if not required.issubset(ckeys):
                    raise AssertionError(f'missing AdamW state at step={step} parameter={i}: {sorted(required - ckeys)}')
    for i in range(3):
        noise_key = f'noise/{i}'
        diff = np.max(np.abs(ca[noise_key].astype(np.float64) - oa[noise_key].astype(np.float64)), initial=0)
        checks[f'replayed_noise/{i}'] = {'max_abs': float(diff), 'exact': bool(diff == 0), 'pass': bool(diff == 0)}
        if diff != 0:
            result['passed'] = False
    noise_stats = []
    for i, meta in enumerate(cm['noise_meta']):
        arr = ca[f'noise/{i}']
        bound = meta['bound']
        stat = {'index': i, 'alpha': meta['alpha'], 'bound': bound,
                'max_abs': float(np.max(np.abs(arr))), 'std': float(arr.std()),
                'nonzero': bool(np.any(arr != 0)), 'in_bound': bool(np.max(np.abs(arr)) <= bound + 1e-6)}
        stat['pass'] = stat['nonzero'] and stat['in_bound']
        noise_stats.append(stat)
        if not stat['pass']:
            result['passed'] = False
    result['candidate_noise_validation'] = noise_stats
    result['oracle_independent_noise_probe'] = om['noise_probe']
    result['candidate_noise_probe'] = cm['noise_probe']
    result['candidate_loss_log'] = cm['logs']
    result['oracle_loss_log'] = om['logs']
    candidate_losses = [x['values']['loss'] for x in cm['logs'] if 'loss' in x['values']]
    oracle_losses = [x['values']['loss'] for x in om['logs'] if 'loss' in x['values']]
    if len(candidate_losses) != 3 or len(oracle_losses) != 3:
        raise AssertionError(f'expected three logged losses on both sides, got {candidate_losses} / {oracle_losses}')
    result['loss_comparison'] = []
    for i, (candidate_loss, oracle_loss) in enumerate(zip(candidate_losses, oracle_losses), 1):
        metric = tensor_compare(np.asarray([candidate_loss]), np.asarray([oracle_loss]))
        metric.update(step=i, candidate=float(candidate_loss), oracle=float(oracle_loss))
        result['loss_comparison'].append(metric)
        if not metric['pass']:
            result['passed'] = False
    result['parameter_update_summary'] = []
    init_names = cm['trainable_names']
    any_nonzero_update = False
    for i, name in enumerate(init_names):
        initial = ca[f'initial/{i}'].astype(np.float64)
        final = ca[f'param/3/{i}'].astype(np.float64)
        delta = final - initial
        summary = {'name': name, 'shape': list(initial.shape), 'numel': int(initial.size),
                   'candidate_update_l2': float(np.linalg.norm(delta)),
                   'candidate_update_nonzero': bool(np.any(delta != 0)),
                   'oracle_update_l2': float(np.linalg.norm(oa[f'param/3/{i}'].astype(np.float64) -
                                                             oa[f'initial/{i}'].astype(np.float64)))}
        result['parameter_update_summary'].append(summary)
        any_nonzero_update |= summary['candidate_update_nonzero']
    result['parameter_update_nonzero_any'] = bool(any_nonzero_update)
    if not any_nonzero_update:
        result['passed'] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    if not result['passed']:
        raise SystemExit('CUDA-16 NEFTune numeric comparison failed; see ' + str(args.output))
    print(json.dumps({'passed': True, 'compared_tensors': len(ckeys),
                      'nonzero_updates': sum(x['candidate_update_nonzero'] for x in result['parameter_update_summary']),
                      'noise_calls': len(noise_stats), 'output': str(args.output)}, sort_keys=True))


if __name__ == '__main__':
    main()
