"""Check only the two enabled original example cases and complete startup audit."""
import json
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
entry_rc = int(sys.argv[2])
log = (run / 'official-parser.log').read_text(errors='replace')
errors = []
if entry_rc:
    errors.append(f'original entry exit {entry_rc}')
nonstream = log.split('=== Non-streaming Inference Example ===', 1)
stream = log.split('=== Streaming Inference Example ===', 1)
if len(nonstream) != 2 or len(stream) != 2:
    errors.append('missing one or both original cases')
else:
    n = nonstream[1].split('=== Streaming Inference Example ===', 1)[0]
    s = stream[1]
    if '=== Reasoning Content ===' not in n or '=== Final Answer ===' not in n or '=== Finish Reason ===' not in n:
        errors.append('non-stream response structure missing')
    if 'No reasoning content detected' in n:
        errors.append('non-stream qwen3 reasoning content missing')
    answer = n.split('=== Final Answer ===', 1)[-1].split('=== Finish Reason ===', 1)[0]
    if not re.search(r'9\.8\b', answer):
        errors.append('non-stream final answer does not identify 9.8 as greater')
    if 'Reason:' not in n or 'None' in n.split('Reason:', 1)[-1].splitlines()[0]:
        errors.append('non-stream finish reason missing')
    if '=== Inference Complete ===' not in s:
        errors.append('stream did not complete')
    if 'Reasoning:' not in s:
        errors.append('stream reasoning deltas missing')
    content = ''.join(re.findall(r'Content: (.*?)(?=Reasoning: |Content: |\n=== Inference Complete ===|\Z)', s, re.S))
    if not re.search(r'\b42\b', content):
        errors.append('stream final content does not contain 42')
audits = []
for p in sorted(run.glob('official-parser-process-start-audit-*.json')):
    audits.append(json.loads(p.read_text()))
if not audits:
    errors.append('missing process-start audit')
if audits and not any(a.get('jittor_module_loaded_by_exit') and a.get('cuda_available') is True for a in audits):
    errors.append('no audited process used Jittor CUDA')
for a in audits:
    if a.get('strict_env_at_process_start') != '0' or a.get('strict_env_at_process_exit') != '0':
        errors.append(f"audit {a.get('pid')} strict policy drift")
    if a.get('shim_env_at_process_start') != '1' or a.get('shim_env_at_process_exit') != '1':
        errors.append(f"audit {a.get('pid')} shim drift")
    if a.get('diagnostics_module_loaded_by_exit'):
        if a.get('swallowed_counts') or a.get('swallowed_records'):
            errors.append(f"audit {a.get('pid')} fallback nonzero")
        if not a.get('diagnostics_source_matches_expected'):
            errors.append(f"audit {a.get('pid')} diagnostics source drift")
    if a.get('jittor_module_loaded_by_exit') and (a.get('jittor_use_cuda') != 1 or a.get('cuda_available') is not True):
        errors.append(f"audit {a.get('pid')} actual CUDA missing")
    if a.get('jittor_module_loaded_by_exit') and not a.get('diagnostics_module_loaded_by_exit'):
        errors.append(f"audit {a.get('pid')} diagnostics missing")
result = {'task_id': 'T04-INFER-VLLM-REASONING-PARSER-20261122', 'original_entry_exit_code': entry_rc,
          'process_audits': len(audits), 'audited_pids': [a.get('pid') for a in audits],
          'nonstream_structure': len(nonstream) == 2 and '=== Final Answer ===' in nonstream[1],
          'stream_complete': len(stream) == 2 and '=== Inference Complete ===' in stream[1],
          'errors': errors, 'status': 'pass' if not errors else 'fail'}
print(json.dumps(result, indent=2))
raise SystemExit(bool(errors))
