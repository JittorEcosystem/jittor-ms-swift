# Copyright (c) ModelScope Contributors. All rights reserved.
import argparse
import json
import math
import os
from typing import List

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

MODEL = 'Shanghai_AI_Laboratory/internlm2-1_8b-reward'
MESSAGES = [{
    'role': 'user',
    'content': "Hello! What's your name?"
}, {
    'role': 'assistant',
    'content': 'My name is InternLM2! A helpful AI assistant. What can I do for you?'
}]


def infer_batch(engine: 'InferEngine', infer_requests: List['InferRequest']):
    resp_list = engine.infer(infer_requests)
    print(f'messages0: {infer_requests[0].messages}')
    print(f'response0: {resp_list[0].choices[0].message.content}')
    return resp_list


def run(args, jt=None):
    if args.output_json and not args.smoke:
        raise ValueError('--output-json requires --smoke.')

    fallback_before = int(jt.core.backend_fallback_count()) if jt is not None else None
    from swift import InferRequest, TransformersEngine
    import torch

    engine = TransformersEngine(args.model, max_batch_size=64)
    if args.smoke:
        infer_requests = [InferRequest(messages=MESSAGES)]
    else:
        # Preserve the upstream 1000-example dataset demonstration by default.
        from swift import load_dataset

        dataset = load_dataset(['AI-ModelScope/alpaca-gpt4-data-zh#1000'], seed=42)[0]
        print(f'dataset: {dataset}')
        infer_requests = [InferRequest(**data) for data in dataset]

    parameter_count = 0
    parameter_dtypes = set()
    all_parameters_on_cuda = True
    for name, value in engine.model.named_parameters():
        if jt is not None:
            if not isinstance(value, jt.Var) or value.location() != 'device':
                raise RuntimeError(f'Model parameter is not physically resident on CUDA: {name}')
        elif value.device.type != 'cuda':
            raise RuntimeError(f'Oracle model parameter is not on CUDA: {name}')
        parameter_count += int(value.numel())
        parameter_dtypes.add(str(value.dtype).replace('torch.', '', 1))

    responses = infer_batch(engine, infer_requests)
    if args.output_json:
        if len(responses) != 1:
            raise ValueError(f'Expected one response, got {len(responses)}.')
        score = float(responses[0].choices[0].message.content)
        if not math.isfinite(score):
            raise ValueError(f'Reward score must be finite, got {score}.')
        if jt is not None:
            jt.sync_all()
            fallback_after = int(jt.core.backend_fallback_count())
            if fallback_after != fallback_before:
                raise RuntimeError('A backend fallback occurred during reward inference.')
        else:
            torch.cuda.synchronize()
            fallback_after = None
        record = {'model': MODEL, 'model_path': args.model, 'messages': MESSAGES, 'score': score,
                  'backend': args.backend, 'parameter_count': parameter_count,
                  'parameter_dtypes': sorted(parameter_dtypes),
                  'all_parameters_on_cuda': all_parameters_on_cuda,
                  'torch_version': str(torch.__version__),
                  'hardware': torch.cuda.get_device_name(),
                  'job_id': os.getenv('SLURM_JOB_ID'),
                  'node': os.getenv('SLURMD_NODENAME') or os.getenv('HOSTNAME'),
                  'fallback_before': fallback_before, 'fallback_after': fallback_after}
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
            f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('jittor', 'torch'), default='jittor')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--smoke', action='store_true', help='Run one fixed local reward-model request.')
    parser.add_argument('--output-json', help='Write fixed request and reward score to this path.')
    args = parser.parse_args()

    if args.backend == 'jittor':
        os.environ['JITTOR_TORCH_SHIM'] = '1'
        import jittor as jt

        with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
            run(args, jt=jt)
    else:
        run(args)
