# Copyright (c) ModelScope Contributors. All rights reserved.
import argparse
from dataclasses import asdict
import json
import math

from swift.infer_engine import InferClient, InferRequest

MODEL = 'Shanghai_AI_Laboratory/internlm2-1_8b-reward'
MESSAGES = [{
    'role': 'user',
    'content': "Hello! What's your name?"
}, {
    'role': 'assistant',
    'content': 'My name is InternLM2! A helpful AI assistant. What can I do for you?'
}]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-json', help='Write the HTTP response score and schema summary.')
    args = parser.parse_args()

    engine = InferClient(host='127.0.0.1', port=8000)
    models = engine.models
    assert models, 'The reward-model server returned an empty model list.'
    print(f'models: {models}')

    # Use the server-advertised ID: Swift requires an explicit model whenever
    # multiple models are registered, and the ID can vary across deployments.
    model = models[0]
    resp_list = engine.infer([InferRequest(messages=MESSAGES)], model=model)
    assert len(resp_list) == 1, f'Expected one response, got {len(resp_list)}.'
    response = resp_list[0]
    assert len(response.choices) == 1, f'Expected one choice, got {len(response.choices)}.'
    score = float(response.choices[0].message.content)
    assert math.isfinite(score), f'Reward score must be finite, got {score}.'
    print(f'messages: {MESSAGES}')
    record = {'model': MODEL, 'messages': MESSAGES, 'score': score, 'models': models,
              'usage': asdict(response.usage), 'response_model': response.model,
              'choice_count': len(response.choices)}
    print(json.dumps(record, ensure_ascii=False))
    if args.output_json:
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
            f.write('\n')
