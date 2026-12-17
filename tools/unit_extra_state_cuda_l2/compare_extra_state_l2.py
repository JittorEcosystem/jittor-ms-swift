"""Compare only the original classifier serialization assertion operands."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def inspect(directory, name, backend):
    report_path = directory / (name + '-official.json')
    report = json.loads(report_path.read_text())
    assert report['exit_code'] == 0 and not report['collection_errors']
    assert len(report['collected']) == 1
    node = report['collected'][0]
    assert node.endswith('::' + name)
    assert report['upstream_commit'] == 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
    assert report['backend'] == backend
    if backend == 'torch':
        assert '/site-packages/torch/' in report['torch_file']
        assert '/compat/' not in report['torch_file']
    else:
        assert '/compat/shim/resources/torch/' in report['torch_file']
    assert {r['when'] for r in report['reports']} == {'setup', 'call', 'teardown'}
    assert all(r['outcome'] == 'passed' and not r.get('wasxfail') for r in report['reports'])
    if backend == 'jittor':
        assert report['fallback_before'] == report['fallback_after'] == 0
    trace_path = directory / (name + '-placement.jsonl')
    checks = [json.loads(line) for line in trace_path.read_text().splitlines()]
    checks = [r for r in checks if r['kind'] == 'original_assertion_allclose']
    assert len(checks) == 1
    check = checks[0]
    assert check['devices'] == ['cuda:0', 'cuda:0'] and check['result'] is True
    assert check['left_dtype'] == check['right_dtype'] == 'torch.float32'
    capture = directory / check['capture_file']
    with np.load(capture, allow_pickle=False) as archive:
        values = {k: archive[k].copy() for k in ['left', 'right']}
    for value in values.values():
        assert value.shape == (2, 768) and value.dtype == np.dtype('float32')
        assert np.isfinite(value).all() and np.equal(value, 2.).all()
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [report_path, trace_path, capture]}
    return node, values, hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('native', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = []
    for name in ['test_swift_extra_state_dict', 'test_swift_modules_to_save']:
        node, native, nh = inspect(args.native, name, 'torch')
        other_node, candidate, ch = inspect(args.candidate, name, 'jittor')
        assert node == other_node
        for key in native:
            np.testing.assert_array_equal(native[key], candidate[key])
        records.append({'nodeid': node, 'strict_classifier_operands_equal': True,
                        'native_hashes': nh, 'candidate_hashes': ch})
    result = {'results': records, 'scope': 'original classifier save/reload operands only',
              'gradient_applicability': 'N/A: original checks tensor persistence, has no forward/loss/backward',
              'training_optimizer_resume_claim': False, 'performance_claim': False,
              'whole_C_goal_complete': False}
    assert not args.output.exists()
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
