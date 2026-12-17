"""Audit real top-k CUDA reports and compare captured original helper outputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

PREFIX = 'tests/utils/test_assemble_teacher_topk_logprobs.py::'
NODES = {PREFIX + name for name in (
    'TestPacked::test_single_sample', 'TestPacked::test_two_samples',
    'TestNonPacked::test_no_offset', 'TestNonPacked::test_with_offsets')}
UPSTREAM = 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def official(path, backend):
    record = json.loads(path.read_text())
    require(record['upstream_commit'] == UPSTREAM, 'Wrong upstream source')
    require(record['backend'] == backend and record['device'] == 'cuda', 'Wrong backend/device')
    require(record['exit_code'] == 0, 'Official test failed')
    require(len(record['collected']) == 4 and set(record['collected']) == NODES, 'Wrong collection')
    phases = [(row['nodeid'], row['when']) for row in record['reports']]
    require(len(phases) == 12 and set(phases) == {
        (node, phase) for node in NODES for phase in ('setup', 'call', 'teardown')},
        'Missing or repeated original phases')
    require(all(row['outcome'] == 'passed' and not row.get('wasxfail')
                for row in record['reports']), 'Original phase not passed')
    if backend == 'jittor':
        require(record['fallback_before'] == record['fallback_after'] == 0, 'Fallback observed')
    return record


def trace(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    require(len(rows) == 4, 'Expected exactly four helper calls')
    require({row['node_id'] for row in rows} == NODES, 'Wrong traced nodes')
    for row in rows:
        require(row['kind'] == 'helper_output' and row['original_device'] == 'cpu'
                and row['configured_device'] == 'cuda:0', 'Wrong fixture configuration')
        require(len(row['tensors']) == 2, 'Missing logits or index output')
        for tensor in row['tensors']:
            require(tensor['device'] == 'cuda:0', 'Output did not reside on CUDA')
    return {row['node_id']: row for row in rows}


def values_equal(a, b, integer):
    if isinstance(a, list) or isinstance(b, list):
        return (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
                and all(values_equal(x, y, integer) for x, y in zip(a, b)))
    if a is None or b is None:
        return a is b
    if integer:
        return a == b
    return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)


def main():
    parser = argparse.ArgumentParser()
    for name in ('oracle_report', 'candidate_report', 'oracle_trace', 'candidate_trace', 'output'):
        parser.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Refuse to overwrite evidence')
    result = {'passed': False, 'upstream_commit': UPSTREAM, 'checks': [],
              'source_sha256': {name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
                                for name in ('oracle_report', 'candidate_report',
                                             'oracle_trace', 'candidate_trace')}}
    try:
        official(args.oracle_report, 'torch')
        official(args.candidate_report, 'jittor')
        native, candidate = trace(args.oracle_trace), trace(args.candidate_trace)
        for node in sorted(NODES):
            for index, (a, b) in enumerate(zip(native[node]['tensors'], candidate[node]['tensors'])):
                for field in ('shape', 'dtype', 'finite', 'posinf', 'neginf'):
                    require(a[field] == b[field], node + ': mismatched ' + field)
                require(values_equal(a['values'], b['values'], index == 1),
                        node + ': output mismatch')
                result['checks'].append({'node_id': node, 'output_index': index, 'passed': True})
        result['passed'] = True
    except (ValueError, KeyError, TypeError) as error:
        result['error'] = str(error)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
