"""Fresh-process public Swift CUDA adapter reload receipt for one GKD subcase."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

base = Path(os.environ['T04_GKD_MODEL']).resolve()
checkpoint = Path(os.environ['T04_GKD_CHECKPOINT']).resolve()
prompt = os.environ['T04_GKD_RELOAD_PROMPT']
dataset = Path(os.environ['T04_GKD_RELOAD_DATASET']).resolve()
receipt = Path(os.environ['T04_GKD_RELOAD_RECEIPT']).resolve()
core = Path(os.environ['T04_GKD_EXPECTED_CORE']).resolve()
expected_sha = os.environ['T04_GKD_EXPECTED_CORE_SHA256']

with jt.runtime.scope(use_cuda=1, backend_fallback='error'), forbid_backend_fallbacks():
    before = int(jt.core.backend_fallback_count())
    from swift import InferArguments, infer_main
    result = infer_main(InferArguments(
        model=str(base), model_type='qwen2', template='qwen', adapters=[str(checkpoint)],
        infer_backend='transformers', torch_dtype='float32', device_map='cuda:0',
        max_new_tokens=12, stream=False, load_args=False, use_hf=False,
        val_dataset=[str(dataset)],
        val_dataset_sample=1, result_path=str(receipt.with_suffix('.jsonl'))))
    output_file = receipt.with_suffix('.jsonl')
    if not output_file.is_file() or output_file.stat().st_size == 0:
        raise AssertionError(f'infer_main emitted no output file: {result}')
    rows = [json.loads(line) for line in output_file.read_text().splitlines() if line.strip()]
    if not rows:
        raise AssertionError('infer_main emitted no rows')
    text = str(rows[-1].get('response') or rows[-1].get('text') or '').strip()
    if not text:
        raise AssertionError(f'infer_main response is empty: {rows[-1]}')
    mapped = set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        if 'jittor_core' in line and '.so' in line:
            path = line.rsplit(maxsplit=1)[-1]
            if path.startswith('/') and Path(path).is_file():
                mapped.add(Path(path).resolve())
    actual_sha = hashlib.sha256(core.read_bytes()).hexdigest()
    after = int(jt.core.backend_fallback_count())
    if mapped != {core} or actual_sha != expected_sha or before != 0 or after != before:
        raise AssertionError(f'core/fallback mismatch mapped={mapped} before={before} after={after}')
    receipt.write_text(json.dumps({
        'pid': os.getpid(), 'model': str(base), 'checkpoint': str(checkpoint),
        'dataset': str(dataset), 'prompt': prompt,
        'response': text, 'loaded_core': str(core), 'core_sha256': actual_sha,
        'fallback_before': before, 'fallback_after': after, 'fallback_delta': after - before,
        'swift_version': importlib.metadata.version('ms-swift'),
        'jittor_version': importlib.metadata.version('jittor'),
    }, sort_keys=True, indent=2) + '\n')
