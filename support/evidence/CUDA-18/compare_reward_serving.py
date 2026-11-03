#!/usr/bin/env python3
import json
import math
from pathlib import Path
import sys

ATOL = 5e-3
RTOL = 5e-3
HTTP_ATOL = 1e-5
HTTP_RTOL = 1e-5


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def close(a, b, atol, rtol):
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= atol + rtol * abs(b)


def main(root):
    root = Path(root)
    oracle = load(root / 'oracle.json')
    candidate = load(root / 'candidate.json')
    client = load(root / 'client.json')
    server = load(root / 'server-runtime.json')
    report = {
        'status': 'failed',
        'model': candidate['model'],
        'messages': candidate['messages'],
        'tolerances': {'oracle_candidate_atol': ATOL, 'oracle_candidate_rtol': RTOL,
                       'candidate_http_atol': HTTP_ATOL, 'candidate_http_rtol': HTTP_RTOL},
        'checks': {},
    }
    checks = report['checks']
    checks['same_model_and_input'] = (
        oracle['model'] == candidate['model'] == client['model']
        and oracle['messages'] == candidate['messages'] == client['messages']
    )
    checks['same_parameter_count'] = oracle['parameter_count'] == candidate['parameter_count']
    checks['all_parameter_dtypes_match'] = oracle['parameter_dtypes'] == candidate['parameter_dtypes']
    checks['oracle_and_candidate_parameters_on_cuda'] = (
        oracle.get('all_parameters_on_cuda') is True
        and candidate.get('all_parameters_on_cuda') is True
    )
    checks['finite_native_and_candidate_scores'] = (
        math.isfinite(oracle['score']) and math.isfinite(candidate['score'])
    )
    checks['native_vs_jittor_score'] = close(oracle['score'], candidate['score'], ATOL, RTOL)
    checks['candidate_fallback_zero_delta'] = (
        candidate['fallback_before'] == candidate['fallback_after']
    )
    checks['candidate_model_parameters_on_cuda'] = (
        candidate['parameter_count'] > 0 and candidate.get('all_parameters_on_cuda') is True
    )
    checks['server_fallback_zero_delta'] = server['fallback_before'] == server['fallback_after']
    checks['server_job_matches'] = server['job_id'] == candidate['job_id']
    checks['http_single_choice'] = client['choice_count'] == 1
    checks['http_models_nonempty'] = bool(client['models'])
    checks['http_usage_present'] = client['usage'].get('prompt_tokens', 0) > 0
    checks['http_finite_score'] = math.isfinite(client['score'])
    checks['candidate_vs_http_score'] = close(
        candidate['score'], client['score'], HTTP_ATOL, HTTP_RTOL
    )
    report['scores'] = {
        'native_torch_cuda': oracle['score'],
        'jittor_cuda': candidate['score'],
        'http_response': client['score'],
        'native_vs_jittor_abs': abs(oracle['score'] - candidate['score']),
        'direct_vs_http_abs': abs(candidate['score'] - client['score']),
    }
    report['runtime'] = {
        'oracle': {k: oracle.get(k) for k in ('job_id', 'node', 'hardware', 'backend',
                                             'parameter_count', 'parameter_dtypes')},
        'candidate': {k: candidate.get(k) for k in ('job_id', 'node', 'hardware', 'backend',
                                                   'parameter_count', 'parameter_dtypes',
                                                   'all_parameters_on_cuda')},
        'server': server,
        'http': {k: client.get(k) for k in ('response_model', 'models', 'choice_count', 'usage')},
    }
    if all(checks.values()):
        report['status'] = 'pass'
    (root / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                          encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['status'] == 'pass' else 1


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: compare_reward_serving.py RUN_DIR')
    raise SystemExit(main(sys.argv[1]))
