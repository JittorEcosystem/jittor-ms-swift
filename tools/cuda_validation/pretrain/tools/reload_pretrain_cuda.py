"""Independent process reload through the public Swift infer_main API."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

model = Path(os.environ['T04_PRETRAIN_MODEL']).resolve()
data = Path(os.environ['T04_PRETRAIN_DATA']).resolve()
checkpoint = Path(os.environ['T04_PRETRAIN_RELOAD_CHECKPOINT']).resolve()
receipt = Path(os.environ['T04_PRETRAIN_RELOAD_RECEIPT']).resolve()
result_path = Path(os.environ['T04_PRETRAIN_RELOAD_RESULT']).resolve()
core = Path(os.environ['T04_PRETRAIN_EXPECTED_CORE']).resolve()
expected_core_sha = os.environ['T04_PRETRAIN_CORE_SHA256']

with jt.runtime.scope(use_cuda=1, backend_fallback='error'), forbid_backend_fallbacks():
    before = int(jt.core.backend_fallback_count())
    from swift import InferArguments, infer_main
    result = infer_main(InferArguments(
        model=str(model), model_type='qwen2', template='qwen', adapters=[str(checkpoint)],
        infer_backend='transformers', torch_dtype='float32', device_map='cuda:0',
        max_new_tokens=8, stream=False, load_args=False, use_hf=False,
        val_dataset=[str(data)], val_dataset_sample=1, result_path=str(result_path)))
    if not result_path.is_file() or result_path.stat().st_size == 0:
        raise AssertionError(f'public infer_main wrote no result: {result!r}')
    rows = [json.loads(x) for x in result_path.read_text().splitlines() if x.strip()]
    if not rows:
        raise AssertionError('public infer_main returned no result rows')
    response = str(rows[-1].get('response') or rows[-1].get('text') or '').strip()
    if not response:
        raise AssertionError(f'public infer_main response is empty: {rows[-1]!r}')
    mapped = set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        if 'jittor_core' in line and '.so' in line:
            p = line.rsplit(maxsplit=1)[-1]
            if p.startswith('/') and Path(p).is_file():
                mapped.add(Path(p).resolve())
    actual_core = hashlib.sha256(core.read_bytes()).hexdigest()
    after = int(jt.core.backend_fallback_count())
    if mapped != {core} or actual_core != expected_core_sha or before != 0 or after != before:
        raise AssertionError(f'core/fallback mismatch: mapped={mapped} before={before} after={after}')
    receipt.write_text(json.dumps({
        'pid': os.getpid(), 'model': str(model), 'checkpoint': str(checkpoint),
        'dataset': str(data), 'response': response, 'loaded_core': str(core),
        'loaded_core_sha256': actual_core, 'fallback_before': before,
        'fallback_after': after, 'fallback_delta': after - before,
        'swift_version': importlib.metadata.version('ms-swift'),
        'jittor_version': importlib.metadata.version('jittor'),
        'infer_backend': 'transformers', 'device_map': 'cuda:0'}, indent=2, sort_keys=True) + '\n')
