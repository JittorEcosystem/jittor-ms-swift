"""Run the unchanged official FULL-SFT test with only local cached model/data substituted."""
import difflib
import hashlib
import json
import os
from pathlib import Path
import sys

repo = Path(os.environ['CUDA01_REPO']).resolve()
state = Path(os.environ['CUDA01_STATE']).resolve()
job = os.environ['SLURM_JOB_ID']
source = repo / 'upstream/snapshot/tests/train/test_sft.py'
source_bytes = source.read_bytes()
source_text = source_bytes.decode('utf-8')
function = 'def test_full_sft_minimal():'
start = source_text.index(function)
end = source_text.find('\n\ndef ', start + len(function))
if end < 0:
    end = len(source_text)
original_body = source_text[start:end]
model_value = "model='Qwen/Qwen2-0.5B'"
dataset_value = "dataset=['AI-ModelScope/alpaca-gpt4-data-zh#20']"
if original_body.count(model_value) != 1 or original_body.count(dataset_value) != 1:
    raise RuntimeError('Pinned official test body changed; refusing an unreviewed adaptation')
model = state / 'output/protocol-150407/model'
dataset = state / 'output/protocol-150407/seed0-jittor.work/train.jsonl'
if not (model / 'config.json').is_file() or not (model / 'model.safetensors').is_file() or not dataset.is_file():
    raise FileNotFoundError('The retained tiny checkpoint and fixed JSONL are required')
adapted_body = original_body.replace(model_value, "model='" + str(model) + "'", 1)
adapted_body = adapted_body.replace(dataset_value, "dataset=['" + str(dataset) + "']", 1)
dataset_line = "dataset=['" + str(dataset) + "'],"
if adapted_body.count(dataset_line) != 1:
    raise RuntimeError('Adapted dataset argument did not match the official call')
adapted_body = adapted_body.replace(dataset_line, dataset_line + "\n            model_type='llama',", 1)
model_type_line = "model_type='llama',"
if adapted_body.count(model_type_line) != 1:
    raise RuntimeError('Local model_type argument was not inserted exactly once')
adapted_body = adapted_body.replace(model_type_line, model_type_line + "\n            template='llama',", 1)
template_line = "template='llama',"
if adapted_body.count(template_line) != 1:
    raise RuntimeError('Local template argument was not inserted exactly once')
adapted_body = adapted_body.replace(template_line, template_line + "\n            report_to=[],", 1)
adapted_text = source_text[:start] + adapted_body + source_text[end:]
copy_root = state / ('output/snapshot-adapted-' + job)
test_file = copy_root / 'tests/train/test_sft.py'
test_file.parent.mkdir(parents=True, exist_ok=False)
test_file.write_text(adapted_text, encoding='utf-8')
diff = ''.join(difflib.unified_diff(source_text.splitlines(True), adapted_text.splitlines(True),
                                    fromfile='official/test_sft.py', tofile='local-adapted/test_sft.py'))
if diff.count('\n+') + diff.count('\n-') > 14 or 'model/Qwen' in diff:
    raise RuntimeError('Unexpected adaptation width')
(copy_root / 'adaptation.diff').write_text(diff, encoding='utf-8')

# Import Jittor before the torch shim, matching the integration's required import order.
sys.path[:0] = [str(repo / 'tools'), str(repo / 'tools/training')]
os.environ.update(JITTOR_TORCH_SHIM='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                  PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', MODELSCOPE_OFFLINE='1')
from _ecosystem_runner import _import_torch, _configure_tf32
_import_torch('jittor')
import jittor as jt
from runtime_context import runtime
import pytest

record = {'official_test_file': 'upstream/snapshot/tests/train/test_sft.py',
          'official_nodeid': 'tests/train/test_sft.py::test_full_sft_minimal',
          'adapted_test_file': str(test_file),
          'adaptation': {'changed_fields': ['model', 'dataset', 'model_type', 'template', 'report_to'],
                         'model': str(model), 'dataset': str(dataset),
                         'model_type': 'llama', 'template': 'llama', 'report_to': [],
                         'preserved': ['test function', 'tuner_type=full', 'max_steps=1',
                                       'batch_size=1', 'gradient_accumulation_steps=1',
                                       'save_steps=1', 'split_dataset_ratio=0.01',
                                       'assert os.path.isdir(result[\'last_model_checkpoint\'])']},
          'collected': [], 'reports': []}

class Evidence:
    def pytest_collection_finish(self, session):
        record['collected'] = [item.nodeid for item in session.items]
    def pytest_runtest_logreport(self, report):
        record['reports'].append({'nodeid': report.nodeid, 'when': report.when,
                                  'outcome': report.outcome,
                                  'wasxfail': getattr(report, 'wasxfail', None),
                                  'detail': str(report.longrepr) if report.longrepr else None})

output = state / ('output/test-acceptance-' + job + '.json')
if output.exists():
    raise FileExistsError(output)
with runtime('jittor', 'cuda', 'ms-swift', '4.5.2') as (torch, backend, identity):
    record['runtime_identity'] = identity
    record['device'] = 'cuda'
    record['gpu'] = torch.cuda.get_device_name()
    record['test_file_sha256_official'] = hashlib.sha256(source_bytes).hexdigest()
    record['test_file_sha256_adapted'] = hashlib.sha256(test_file.read_bytes()).hexdigest()
    record['adaptation_diff_sha256'] = hashlib.sha256(diff.encode()).hexdigest()
    record['model_artifacts_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in sorted(model.iterdir()) if p.is_file()}
    record['dataset_sha256'] = hashlib.sha256(dataset.read_bytes()).hexdigest()
    record['fallback_policy'] = 'error'
    record['fallback_before'] = int(backend.core.backend_fallback_count())
    # Run one copied node; only local model, dataset, and model-type inputs differ.
    os.chdir(copy_root)
    status = int(pytest.main(['-c', str(repo / 'upstream/runner.ini'), '--rootdir', str(copy_root),
                              '--confcutdir', str(copy_root),
                              '-p', 'no:cacheprovider', '-q', '-ra',
                              'tests/train/test_sft.py::test_full_sft_minimal'],
                             plugins=[Evidence()]))
    jt.sync_all()
    record['fallback_after'] = int(backend.core.backend_fallback_count())
    record['exit_code'] = status
    record['passed'] = sum(r['when'] == 'call' and r['outcome'] == 'passed' and not r['wasxfail']
                           for r in record['reports'])
    record['failed'] = sum(r['when'] == 'call' and r['outcome'] == 'failed'
                           for r in record['reports'])
    record['skipped'] = sum(r['outcome'] == 'skipped' for r in record['reports'])
    if (record['collected'] != ['tests/train/test_sft.py::test_full_sft_minimal']
            or record['passed'] != 1 or record['failed'] or record['skipped']
            or record['fallback_after'] != record['fallback_before']):
        status = status or 1
        record['exit_code'] = status
output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'output': str(output), 'nodeid': record['collected'],
                  'exit_code': record['exit_code'], 'passed': record['passed'],
                  'failed': record['failed'], 'skipped': record['skipped']}, ensure_ascii=False),
      flush=True)
raise SystemExit(record['exit_code'])
