"""Compare captured CUDA operands only after verifying shared initialization."""
import argparse
import hashlib
import json
import math
from pathlib import Path

CASES = ['test_swift_lora_forward', 'test_swift_prompt_forward',
         'test_swift_restuner_forward', 'test_swift_side_bert']

def flatten(value):
    return [v for item in value for v in flatten(item)] if isinstance(value, list) else [value]

def read(directory, case):
    report = json.loads((directory / (case + '-official.json')).read_text())
    assert report['exit_code'] == 0 and len(report['reports']) == 3
    assert all(row['outcome'] == 'passed' for row in report['reports'])
    rows = [json.loads(line) for line in (directory / (case + '-placement.jsonl')).read_text().splitlines()]
    shared = [row for row in rows if row['kind'] == 'shared_initialization']
    assert len(shared) == 1
    operands = [row for row in rows if row['kind'] == 'allclose']
    assert len(operands) == 3
    return report, shared[0], operands

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    results = []
    for case in CASES:
        nr, ns, na = read(args.native, case)
        cr, cs, ca = read(args.candidate, case)
        assert nr['collected'] == cr['collected']
        assert ns['mode'] == 'capture' and cs['mode'] == 'replay'
        assert ns['artifact_sha256'] == cs['artifact_sha256']
        assert ns['names'] == cs['names'] and ns['parameter_count'] == cs['parameter_count']
        assert cr['fallback_before'] == cr['fallback_after'] == 0
        pairs = []
        for index, (n, c) in enumerate(zip(na, ca)):
            assert n['devices'] == c['devices'] == ['cuda:0', 'cuda:0']
            assert n['result'] == c['result']
            for side in ['left', 'right']:
                assert n[side + '_shape'] == c[side + '_shape']
                assert n[side + '_dtype'] == c[side + '_dtype']
                nv, cv = flatten(n[side]), flatten(c[side])
                assert len(nv) == len(cv) and len(nv) > 0
                assert all(math.isfinite(v) for v in nv + cv)
                passed = all(abs(x-y) <= 1e-8 + 1e-5*abs(x) for x,y in zip(nv, cv))
                pairs.append(dict(assertion_index=index, operand=side, passed=passed,
                                  max_abs_difference=max(abs(x-y) for x,y in zip(nv, cv))))
        results.append(dict(nodeid=nr['collected'][0], shared_initialization_sha256=ns['artifact_sha256'],
                            operands=pairs, passed=all(pair['passed'] for pair in pairs)))
    summary = dict(rtol=1e-5, atol=1e-8, reference='independent native PyTorch',
                   scope='all captured original allclose operands; shared trainable adapter initialization',
                   results=results, passed=all(row['passed'] for row in results))
    args.output.write_text(json.dumps(summary, indent=2) + '\n')
    raise SystemExit(0 if summary['passed'] else 1)

if __name__ == '__main__':
    main()
