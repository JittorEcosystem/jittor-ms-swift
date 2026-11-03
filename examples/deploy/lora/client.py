#!/usr/bin/env python3
"""Call the real Swift OpenAI-compatible endpoint via its official InferClient."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--requests-json', required=True)
    parser.add_argument('--output-json', required=True)
    parser.add_argument('--model-name', default='lora1')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18020)
    parser.add_argument('--max-tokens', type=int, default=16)
    args = parser.parse_args()

    from swift import InferRequest, RequestConfig
    from swift.infer_engine import InferClient

    payload = json.loads(Path(args.requests_json).read_text())
    infer_requests = [InferRequest(**item) for item in payload['requests']]
    client = InferClient(host=args.host, port=args.port)
    models = client.models
    if args.model_name not in models:
        raise RuntimeError(f'Served adapter {args.model_name!r} absent from model list: {models}')
    responses = client.infer(
        infer_requests,
        RequestConfig(max_tokens=args.max_tokens, temperature=0.0, seed=42),
        model=args.model_name,
    )
    records = []
    for response in responses:
        if len(response.choices) != 1:
            raise RuntimeError(f'Expected one choice; got {len(response.choices)}')
        choice = response.choices[0]
        records.append({
            'text': choice.message.content,
            'finish_reason': choice.finish_reason,
            'token_ids': choice.token_ids,
            'usage': asdict(response.usage) if response.usage else None,
            'response_model': response.model,
        })
    report = {
        'model_name': args.model_name,
        'models': models,
        'requests_sha256': payload['source_sha256'],
        'row_indices': payload['row_indices'],
        'messages': [item['messages'] for item in payload['requests']],
        'responses': records,
    }
    Path(args.output_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
