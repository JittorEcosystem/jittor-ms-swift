"""Audit retained OvisOCR2 original receipts, without claiming numeric L2."""
import ast
import hashlib
import json
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads((ROOT / path).read_text())

def junit(path):
    suites = list(ET.parse(ROOT / path).getroot().iter('testsuite'))
    totals = {k: sum(int(s.get(k, '0')) for s in suites)
              for k in ('tests', 'failures', 'errors', 'skipped')}
    assert totals == dict(tests=1, failures=0, errors=0, skipped=0), totals
    return totals

node = 'tests/test_align/test_template/test_vision.py::test_ovis_ocr2'
native = read('native-reused/runtime-receipt.json')
candidate = read('job-261076/original/runtime-receipt.json')
observed = read('job-261076/original/D-terminal-observation.json')
probe = read('job-261076/first-prefill/report.json')
identity = read('official-case-identity.json')
ready = read('job-261076/submission-readiness.json')
assert identity['passed'] and identity['original_case_and_helper_unchanged']
with tarfile.open(ROOT / 'job-261076/job-source-snapshot.tar.gz') as archive:
    frozen = {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
for name, sha in ready['source_files'].items():
    assert hashlib.sha256(frozen[name]).hexdigest() == sha, name
source = frozen['test_vision_original.py']
assert hashlib.sha256(source).hexdigest() == identity['overlay_sha256']
tree = ast.parse(source)
case = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'test_ovis_ocr2')
assert len([n for n in case.body if isinstance(n, ast.Assert)]) == 4
last = case.body[-1]
assert isinstance(last, ast.Assert) and isinstance(last.test, ast.Compare)
expected = ast.literal_eval(last.test.comparators[0])
calls = observed['calls']
assert len(calls) == 1 and calls[0]['responses'] == [expected]
assert calls[0]['parameter_devices'] == {'cuda:0': 473}
assert calls[0]['parameter_dtypes'] == {'torch.bfloat16': 473}
assert observed['pytest_exit'] == 0 and observed['fallback'] == 0
assert observed['step'] == '261076.0' and observed['actual_gpus'] == 1
assert observed['original_max_tokens'] == 4096
assert native['job_id'] == '255065' and native['step_id'] == '0'
for row in (native, candidate):
    assert row['pytest_exit_code'] == 0 and row['device_count'] == 1
    assert row['media_sha256'] == 'a97f145cb72209768efafc67d894531f7494d91a34752b9c2856f191085b8a69'
assert probe['diagnostic_only'] and not probe['official_acceptance_credit']
assert probe['input_ids_exact_native'] and probe['actual_input_tokens'] == 933
assert probe['fallback'] == 0 and probe['first_token_top8'][0][0] == 19479
assert probe['records'][0]['different'] == 0
assert 'phase=complete\nexit=0' in (ROOT / 'job-261076/exit-status.txt').read_text()
report = dict(passed=True, node_id=node, acceptance_level='L1 original official CUDA',
              candidate_step=observed['step'], native_step_reused='255065.0',
              candidate_junit=junit('job-261076/original/jittor-junit.xml'),
              native_junit=junit('native-reused/native-junit.xml'),
              actual_gpus=1, GPU_UUID=observed['GPU_UUID'], parameters_cuda_BF16=473,
              original_max_tokens=4096, original_assertion_characters=len(expected),
              original_full_OCR_assertion_exact=True,
              actual_output_sha256=hashlib.sha256(expected.encode()).hexdigest(),
              actual_input_tokens=933, input_ids_exact_native=True,
              peak_allocated_bytes=candidate['peak_allocated_bytes'][0],
              fallback=0, recorded_private_profile=True,
              default_installation_certified=False, full_model_numerical_L2=False,
              L3_applicable=False, L4_required=False,
              diagnostic_note='The intentional prefill stop is not an official pass. Nonzero intermediate differences remain; only unchanged original functional assertions are accepted.')
(ROOT / 'acceptance-audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(report, ensure_ascii=False))
