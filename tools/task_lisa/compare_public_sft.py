"""Compare complete per-step public Swift LISA traces from two runtimes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# Task-specific CUDA FP32 trajectory gates. The repository's documented
# representative-configuration protocol requires declaring tolerances per
# configuration; it does not prescribe these values as a project-wide rule.
PARAM_LIMIT = 0.02
GRAD_STATE_LIMIT = 0.02
LOSS_LIMIT = 0.005


def array_sha(array):
    value = np.ascontiguousarray(array)
    return hashlib.sha256(value.view(np.uint8)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oracle', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite comparison output')
    oracle_run = json.loads((args.oracle / 'run.json').read_text())
    candidate_run = json.loads((args.candidate / 'run.json').read_text())
    for run in (oracle_run, candidate_run):
        if (run['steps'], run['dtype'], run['full_tuner'], run['lisa_activated_layers'],
                run['lisa_step_interval'], run['dataset_sha256'], run['model_files_sha256']) != (
                3, 'float32', True, 2, 1, oracle_run['dataset_sha256'], oracle_run['model_files_sha256']):
            raise AssertionError('Run manifests do not describe the same fixed configuration')
    if oracle_run['initial_parameter_sha256'] != candidate_run['initial_parameter_sha256']:
        raise AssertionError('Native and candidate initial model parameter hashes differ')
    if oracle_run['active_layers'] != candidate_run['active_layers']:
        raise AssertionError('Native and candidate per-step LISA masks differ')
    rows = []
    failures = []
    exact_prefixes = ('input/', 'active_layers')
    max_scaled = {'param/': 0.0, 'grad/': 0.0, 'state/': 0.0, 'loss': 0.0}
    for step in range(1, 4):
        with np.load(args.oracle / ('step-%d.npz' % step), allow_pickle=False) as left, \
                np.load(args.candidate / ('step-%d.npz' % step), allow_pickle=False) as right:
            if set(left.files) != set(right.files):
                raise AssertionError('Step %d field set differs' % step)
            for key in sorted(left.files):
                x, y = left[key], right[key]
                if x.shape != y.shape:
                    raise AssertionError('Shape mismatch at step %d %s' % (step, key))
                if key.startswith(('grad_none/', 'state_present/')) or key.startswith(exact_prefixes):
                    if not np.array_equal(x, y):
                        raise AssertionError('Discrete trace differs at step %d %s' % (step, key))
                    rows.append({'step': step, 'field': key, 'kind': 'exact',
                                 'sha256_oracle': array_sha(x), 'sha256_candidate': array_sha(y)})
                    continue
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise AssertionError('Non-finite comparison at step %d %s' % (step, key))
                difference = np.abs(x.astype(np.float64) - y.astype(np.float64))
                scaled = float((difference / np.maximum(np.abs(x.astype(np.float64)), 1e-4)).max(initial=0.0))
                if key.startswith('param/'):
                    limit = PARAM_LIMIT
                elif key.startswith(('grad/', 'state/')):
                    limit = GRAD_STATE_LIMIT
                else:
                    limit = LOSS_LIMIT
                row = {'step': step, 'field': key, 'kind': 'numeric',
                       'max_abs': float(difference.max(initial=0.0)),
                       'max_scaled': scaled,
                       'relative_l2': float(np.linalg.norm(difference) /
                                            max(float(np.linalg.norm(x.astype(np.float64))), 1e-12)),
                       'limit': limit, 'sha256_oracle': array_sha(x),
                       'sha256_candidate': array_sha(y)}
                rows.append(row)
                family = 'loss' if key == 'loss' else next(
                    prefix for prefix in ('state/', 'grad/', 'param/') if key.startswith(prefix))
                max_scaled[family] = max(max_scaled[family], scaled)
                if scaled > limit:
                    failures.append(row)
    summary = {'passed': not failures, 'failed_fields': len(failures),
               'steps': 3, 'fields_compared': len(rows),
               'numeric_fields': sum(row['kind'] == 'numeric' for row in rows),
               'exact_fields': sum(row['kind'] == 'exact' for row in rows),
               'failing_field_names': [row['field'] for row in failures],
               'max_scaled_by_family': max_scaled,
               'oracle_runtime': oracle_run['runtime'],
               'candidate_runtime': candidate_run['runtime'],
               'dataset_sha256': oracle_run['dataset_sha256'],
               'model_files_sha256': oracle_run['model_files_sha256'],
               'comparison': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
                           encoding='utf-8')
    print(json.dumps({key: value for key, value in summary.items() if key != 'comparison'},
                     ensure_ascii=False), flush=True)
    if failures:
        raise AssertionError('Tolerance exceeded in %d fields; full comparison written to %s' %
                             (len(failures), args.output))


if __name__ == '__main__':
    main()
