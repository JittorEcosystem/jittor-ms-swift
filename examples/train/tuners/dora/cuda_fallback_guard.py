"""Run public Swift SFT inside Jittor's strict no-fallback runtime scope."""
import json
import os
from pathlib import Path
import runpy
import sys

import jittor as jt

policy = 'error'
before = None
after = None
status = 'failed'
error = None
try:
    with jt.runtime.scope(backend_fallback=policy):
        before = int(jt.core.backend_fallback_count())
        runpy.run_module('swift.cli.sft', run_name='__main__')
        status = 'completed'
except SystemExit as exc:
    status = 'completed' if exc.code in (None, 0) else 'failed'
    error = None if status == 'completed' else f'SystemExit({exc.code!r})'
    raise
except BaseException as exc:
    error = f'{type(exc).__name__}: {exc}'
    raise
finally:
    if before is not None:
        after = int(jt.core.backend_fallback_count())
        record = {
            'policy': policy,
            'scope': 'entire public swift.cli.sft execution in rank worker',
            'fallback_before': before,
            'fallback_after': after,
            'fallback_delta': after - before,
            'status': status,
            'error': error,
        }
        root = Path(os.environ['DORA_EVIDENCE'])
        root.mkdir(parents=True, exist_ok=True)
        (root / 'fallback-guard.json').write_text(
            json.dumps(record, indent=2, allow_nan=False) + '\n')
        if after != before:
            raise AssertionError(f'backend fallback observed in public SFT: {record}')
