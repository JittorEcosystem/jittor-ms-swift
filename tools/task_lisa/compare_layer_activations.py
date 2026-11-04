#!/usr/bin/env python3
"""Find the earliest differing hidden-state boundary in one-step Qwen2 runs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def summarize(x, y):
    difference = np.abs(x.astype(np.float64) - y.astype(np.float64))
    return {
        'shape': list(x.shape),
        'exact': bool(np.array_equal(x, y)),
        'max_abs': float(difference.max(initial=0.0)),
        'max_scaled': float((difference / np.maximum(np.abs(x.astype(np.float64)), 1e-4)).max(initial=0.0)),
        'relative_l2': float(np.linalg.norm(difference) /
                             max(float(np.linalg.norm(x.astype(np.float64))), 1e-12)),
        'oracle_sha256': hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest(),
        'candidate_sha256': hashlib.sha256(np.ascontiguousarray(y).view(np.uint8)).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oracle', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite output')
    oracle = np.load(args.oracle / 'activations-step-1.npz', allow_pickle=False)
    candidate = np.load(args.candidate / 'activations-step-1.npz', allow_pickle=False)
    if set(oracle.files) != set(candidate.files):
        raise AssertionError('Captured activation keys differ')
    order = ['embed_tokens/output', 'layer.00/input']
    order.extend(('layer.00.input_layernorm/input', 'layer.00.input_layernorm/output'))
    for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
        projection = 'layer.00.self_attn.' + name
        order.extend((f'{projection}/input', f'{projection}/output'))
    order.extend(('layer.00.self_attn/output',
                  'layer.00.post_attention_layernorm/input',
                  'layer.00.post_attention_layernorm/output',
                  'layer.00.mlp/input'))
    for name in ('gate_proj', 'up_proj', 'act_fn', 'down_proj'):
        module = 'layer.00.mlp.' + name
        order.extend((f'{module}/input', f'{module}/output'))
    order.append('layer.00.mlp/output')
    order.append('layer.00/output')
    for i in range(1, 24):
        order.extend((f'layer.{i:02d}/input', f'layer.{i:02d}/output'))
    order.extend(('norm/output', 'lm_head/output'))
    if set(order) != set(oracle.files):
        raise AssertionError('Unexpected activation keys: %r' % sorted(set(oracle.files) ^ set(order)))
    rows = []
    for key in order:
        x, y = oracle[key], candidate[key]
        if x.shape != y.shape:
            raise AssertionError('Shape mismatch at ' + key)
        rows.append({'boundary': key, **summarize(x, y)})
    mismatches = [row for row in rows if not row['exact']]
    summary = {
        'passed_exactly': not mismatches,
        'boundary_count': len(rows),
        'first_differing_boundary': mismatches[0]['boundary'] if mismatches else None,
        'differing_boundaries': len(mismatches),
        'boundaries': rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'boundaries'}), flush=True)


if __name__ == '__main__':
    main()
