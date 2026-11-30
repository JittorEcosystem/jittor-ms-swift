"""Compare complete PaddleOCR trainer state from native and candidate CUDA runs."""

import argparse
import json
import math
from pathlib import Path


def evaluate(path):
    state = json.loads(path.read_text())
    assert state['global_step'] == state['max_steps'] == 125
    assert math.isclose(state['epoch'], 1)
    training = {}
    evaluation = {}
    for row in state['log_history']:
        if 'eval_loss' in row:
            evaluation[row['step']] = {
                'loss': row['eval_loss'],
                'token_accuracy': row['eval_token_acc'],
            }
        if 'grad_norm' in row and 'loss' in row:
            training[row['step']] = {
                'loss': row['loss'],
                'grad_norm': row['grad_norm'],
            }
    assert sorted(evaluation) == [50, 100, 125]
    assert sorted(training) == [1, *range(5, 126, 5)]
    assert all(math.isfinite(value)
               for subset in (training, evaluation)
               for metrics in subset.values()
               for value in metrics.values())
    assert all(metrics['grad_norm'] > 0 for metrics in training.values())
    return training, evaluation


def compare(native, candidate):
    native_training, native_eval = evaluate(native)
    candidate_training, candidate_eval = evaluate(candidate)
    return {
        'completed_steps': 125,
        'matched_train_metric_steps': len(native_training.keys() & candidate_training.keys()),
        'training': [
            {'step': step, 'pytorch': native_training[step], 'jittor': candidate_training[step]}
            for step in sorted(native_training)
        ],
        'evaluation': [
            {'step': step, 'pytorch': native_eval[step], 'jittor': candidate_eval[step]}
            for step in sorted(native_eval)
        ],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pytorch', type=Path)
    parser.add_argument('jittor', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.pytorch, args.jittor), allow_nan=False, indent=2))
