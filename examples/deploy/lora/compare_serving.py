#!/usr/bin/env python3
"""Check that Swift HTTP selected the same live LoRA as direct Jittor inference."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direct-adapter', required=True)
    parser.add_argument('--direct-base', required=True)
    parser.add_argument('--http', required=True)
    parser.add_argument('--server', required=True)
    parser.add_argument('--model-name', default='lora1')
    parser.add_argument('--output-json', required=True)
    args = parser.parse_args()

    adapted, base, http, server = map(read, (args.direct_adapter, args.direct_base, args.http, args.server))
    count = len(adapted['responses'])
    checks = {
        'same_fixed_requests': adapted['requests_sha256'] == base['requests_sha256'] == http['requests_sha256'],
        'same_sample_indices': adapted['row_indices'] == base['row_indices'] == http['row_indices'],
        'adapter_loaded_nonzero': adapted['lora_tensor_count'] > 0 and adapted['lora_nonzero'] > 0 and adapted['lora_l2'] > 0,
        'cuda_direct_parameters': all(
            item['parameter_count'] > 0
            and item['cuda_parameter_count'] == item['parameter_count']
            and item['cuda_parameters_checked']
            for item in (adapted, base)
        ),
        'http_lists_selected_adapter': args.model_name in http['models'] and http['model_name'] == args.model_name,
        'server_uses_jittor_transformers': server['backend'] == 'transformers+jittor-torch-shim',
        'zero_fallback_delta': adapted['fallback_after'] == adapted['fallback_before'] and base['fallback_after'] == base['fallback_before'] and server['fallback_after'] == server['fallback_before'],
        'same_response_count': count > 0 and count == len(base['responses']) == len(http['responses']),
    }
    if checks['same_response_count']:
        checks['http_matches_direct_adapter'] = all(
            adapted['responses'][i]['text'] == http['responses'][i]['text']
            for i in range(count)
        )
        logits_deltas = [
            max(abs(a - b) for a, b in zip(adapted['next_token_logits'][i], base['next_token_logits'][i]))
            for i in range(count)
        ]
        checks['adapter_changes_fixed_output'] = any(
            adapted['responses'][i]['text'] != base['responses'][i]['text']
            for i in range(count)
        ) or any(delta > 1e-6 for delta in logits_deltas)
    else:
        checks['http_matches_direct_adapter'] = False
        checks['adapter_changes_fixed_output'] = False
    report = {
        'status': 'pass' if all(checks.values()) else 'fail',
        'model_path': adapted['model_path'],
        'adapter_path': adapted['adapter_path'],
        'adapter_name': args.model_name,
        'sample_count': count,
        'checks': checks,
        'direct_adapter_responses': adapted['responses'],
        'direct_base_responses': base['responses'],
        'http_responses': http['responses'],
        'max_next_token_logit_delta': max(
            (max(abs(a - b) for a, b in zip(adapted['next_token_logits'][i], base['next_token_logits'][i]))
             for i in range(count)), default=0.0),
        'lora_tensor_count': adapted['lora_tensor_count'],
        'lora_numel': adapted['lora_numel'],
        'lora_nonzero': adapted['lora_nonzero'],
        'lora_l2': adapted['lora_l2'],
        'fallback_deltas': {
            'direct_adapter': adapted['fallback_after'] - adapted['fallback_before'],
            'direct_base': base['fallback_after'] - base['fallback_before'],
            'server': server['fallback_after'] - server['fallback_before'],
        },
        'job_id': adapted.get('job_id'),
        'node': adapted.get('node'),
        'hardware': adapted.get('hardware'),
    }
    Path(args.output_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report['status'] != 'pass':
        raise SystemExit('LoRA HTTP-serving checks failed.')


if __name__ == '__main__':
    main()
