#!/usr/bin/env python3
"""Run fixed direct inference with Swift's TransformersEngine on Jittor CUDA."""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--model-type', default='llama')
    parser.add_argument('--template-type', default='llama')
    parser.add_argument('--requests-json', required=True)
    parser.add_argument('--output-json', required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--max-tokens', type=int, default=16)
    args = parser.parse_args()

    os.environ['JITTOR_TORCH_SHIM'] = '1'
    import jittor as jt
    import torch
    from swift import InferRequest, RequestConfig, TransformersEngine

    payload = json.loads(Path(args.requests_json).read_text())
    infer_requests = [InferRequest(**item) for item in payload['requests']]
    before = int(jt.core.backend_fallback_count())
    with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
        adapters = [args.adapter] if args.adapter else []
        engine = TransformersEngine(
            args.model,
            model_type=args.model_type,
            template_type=args.template_type,
            adapters=adapters,
            max_batch_size=1,
            torch_dtype=torch.float32,
        )
        lora_tensors = []
        parameter_count = 0
        for name, value in engine.model.named_parameters():
            if not isinstance(value, jt.Var) or value.location() != 'device':
                raise RuntimeError(f'Model parameter is not resident on Jittor CUDA: {name}')
            parameter_count += int(value.numel())
            if 'lora' in name.lower():
                lora_tensors.append((name, value))
        if args.adapter and not lora_tensors:
            raise RuntimeError('The requested adapter loaded without any LoRA tensors.')
        lora_nonzero = 0
        lora_numel = 0
        lora_l2_sq = 0.0
        for name, value in lora_tensors:
            array = value.numpy()
            if not bool(np.isfinite(array).all()):
                raise RuntimeError(f'Adapter tensor is non-finite: {name}')
            lora_nonzero += int((array != 0).sum())
            lora_numel += int(array.size)
            lora_l2_sq += float((array.astype('float64') ** 2).sum())
        responses = engine.infer(
            infer_requests,
            RequestConfig(max_tokens=args.max_tokens, temperature=0.0, seed=42),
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
            })
        jt.sync_all()
    after = int(jt.core.backend_fallback_count())
    if before != after:
        raise RuntimeError(f'Jittor backend fallback count changed: {before} -> {after}')
    report = {
        'model_path': args.model,
        'model_type': args.model_type,
        'template_type': args.template_type,
        'adapter_path': args.adapter,
        'backend': 'TransformersEngine+jittor-torch-shim',
        'requests_sha256': payload['source_sha256'],
        'row_indices': payload['row_indices'],
        'messages': [item['messages'] for item in payload['requests']],
        'responses': records,
        'lora_tensor_count': len(lora_tensors),
        'parameter_count': parameter_count,
        'lora_numel': lora_numel,
        'lora_nonzero': lora_nonzero,
        'lora_l2': lora_l2_sq ** 0.5,
        'fallback_before': before,
        'fallback_after': after,
        'job_id': os.getenv('SLURM_JOB_ID'),
        'node': os.getenv('SLURMD_NODENAME') or os.getenv('HOSTNAME'),
        'hardware': torch.cuda.get_device_name(),
    }
    Path(args.output_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
