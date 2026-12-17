"""Verify the original OCR acceptance from authoritative terminal artifacts."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser()
parser.add_argument('--root', required=True, type=Path)
parser.add_argument('--job', required=True)
parser.add_argument('--sacct-file', type=Path)
args = parser.parse_args()
root = args.root
job = root/('job-'+args.job)
step = args.job+'.0'
def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

raw = args.sacct_file.read_text() if args.sacct_file else subprocess.check_output([
    'sacct', '-j', args.job, '-n', '-P',
    '--format=JobID,State,ExitCode,Elapsed,AllocTRES,NodeList',
], text=True)
if not args.sacct_file:
    (job/'sacct-terminal.raw.txt').write_text(raw)
rows = {r[0]: r for line in raw.splitlines() if (r := line.split('|')) and r[0]}
for name in [args.job, step]:
    assert rows[name][1:3] == ['COMPLETED', '0:0'], rows[name]
    assert 'gres/gpu=1' in rows[name][4], rows[name]
exit_text = (job/'exit-status.txt').read_text()
assert 'phase=complete\n' in exit_text and 'exit=0\n' in exit_text

source = root/'test_vision_original.py'
assert sha(source) == '467dd7091511b11f07860dd8d0eb9c21f831f3d46f324517715d5760c24ecdf5'
assert sha(root/'original_driver.py') == '70689a88b9b3b93cc04a089b7e87ca53a24e641e8c652fd6d92ea629aa8a274c'
tree = ast.parse(source.read_text())
case = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'test_got_ocr_hf')
helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_infer_model')
assertion = next(n for n in ast.walk(case) if isinstance(n, ast.Assert))
expected = ast.literal_eval(assertion.test.comparators[0])
assert len(expected) == 200
config = next(n for n in ast.walk(helper) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'RequestConfig')
keywords = {x.arg: x.value for x in config.keywords}
assert ast.literal_eval(keywords['temperature']) == 0
assert ast.literal_eval(keywords['repetition_penalty']) == 1
max_get = next(n for n in ast.walk(helper) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'get' and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == 'max_tokens')
assert ast.literal_eval(max_get.args[1]) == 128
assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'seed_everything' and ast.literal_eval(n.args[0]) == 42 for n in ast.walk(helper))
assert not any(isinstance(n, ast.keyword) and n.arg == 'max_tokens' for n in ast.walk(case))
def input_ids(console):
    for line in console.splitlines():
        if '[INPUT_IDS]' in line:
            return ast.literal_eval(line.split('[INPUT_IDS]', 1)[1].strip())
    raise AssertionError('Missing actual input token receipt')
native_console = root.parents[3]/'support-unit-sol-f/evidence/gotocrhf-native-248066/native-console.log'
actual_ids = input_ids((job/'original.console.log').read_text())
assert len(actual_ids) == 289 and actual_ids == input_ids(native_console.read_text())

terminal = read(job/'original/D-terminal-observation.json')
runtime = read(job/'original/runtime-receipt.json')
device = read(job/'gpu-runtime/gpu-preflight.json')
frozen = read(job/'frozen-LM/frozen-LM-gate.json')
assert terminal['step'] == frozen['step'] == device['step'] == step
assert terminal['pytest_exit'] == runtime['pytest_exit_code'] == 0
assert terminal['actual_gpus'] == runtime['device_count'] == device['actual_gpus'] == 1
assert terminal['fallback'] == 0 and terminal['channels_last_filters'] is False
assert frozen['passed'] and frozen['GPU_UUID'] == device['gpu_uuid']
assert runtime['job_id'] == args.job and runtime['step_id'] == '0'
assert len(terminal['calls']) == 1
call = terminal['calls'][0]
assert call['parameter_devices'] == {'cuda:0': 471}
assert call['parameter_dtypes'] == {'torch.bfloat16': 471}
assert len(call['responses']) == 1 and call['responses'][0][:200] == expected
assert runtime['media_sha256'] == 'a97f145cb72209768efafc67d894531f7494d91a34752b9c2856f191085b8a69'
assert runtime['media_fetches'] and all(r['sha256'] == runtime['media_sha256'] and r['size'] == 626604 for r in runtime['media_fetches'])
junit = ET.parse(job/'original/jittor-junit.xml').getroot()
cases = list(junit.iter('testcase'))
assert len(cases) == 1 and cases[0].get('name') == 'test_got_ocr_hf'
assert not any(list(junit.iter(tag)) for tag in ['failure', 'error', 'skipped'])

cpu_resize = [read(p) for p in (job/'canonical-CPU-resize-evidence').glob('*.json')]
assert cpu_resize and all(r['GPU_used'] == 0 and r['torch_git'] == 'cf30153c4c131c8164ee7798e5022d810682e2cb' for r in cpu_resize)
identity = read(root/'source-identity-r17.json')
core = Path(identity['core'])
for name, row in identity['files'].items(): assert sha(core/name) == row['after_sha256'], name
readiness = read(job/'submission-readiness.json')
for name, expected_sha in readiness['source_files'].items(): assert sha(root/name) == expected_sha, name
assert read(root/'offline-meta-contract.json')['passed']
assert read(root/'offline-imports.json')['original_node_collected']
assert read(root/'assets-reverified-r17.json')['passed']

result = dict(
    passed=True, node_id='tests/test_align/test_template/test_vision.py::test_got_ocr_hf',
    scope='Original official CUDA L1 only; diagnostics are not full-model L2/gradient/L4 acceptance',
    candidate_step=step, actual_gpus=1, GPU_UUID=device['gpu_uuid'], node=rows[args.job][5],
    native_original_step_reused='248066.0', original_max_tokens=128,
    original_assertion_characters=200, original_assertion_exact=True,
    original_input_tokens=289, actual_input_ids_bitwise_native=True,
    model_parameters_cuda_BF16=471, backend_fallback=0,
    frozen_LM_diagnostic_passed=True, CPU_meta_contract_passed=True,
    preprocessing='Fixed Native Torch CPU uint8 antialiased bicubic resize bridge;zero GPU',
    candidate_model_mathematics='Jittor CUDA', core=str(core),
    source_identity_sha256=sha(root/'source-identity-r17.json'),
    junit_sha256=sha(job/'original/jittor-junit.xml'),
    actual_prefix_sha256=hashlib.sha256(call['responses'][0][:200].encode()).hexdigest(),
    published=False, main_readback_verified=False,
)
(job/'original-independent-acceptance-audit.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result))
