"""The public status entry must expose reuse without granting device acceptance."""
import copy
import json
from pathlib import Path

import pytest
import ascend_reuse
import support_matrix as sm
import validation_report as vr

ROOT = Path(__file__).resolve().parents[1]


def inputs():
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    results = json.loads((ROOT / 'support/results.json').read_text())
    return sm.report_inputs(scope), results


def test_public_matrix_exposes_exact_reuse_tasks_in_both_languages():
    tasks, results = inputs()
    reuse = ascend_reuse.load_reuse()
    assert len(reuse) == 20
    for english in (False, True):
        matrix = vr.support(tasks, results, english)
        ledger = vr.validation(tasks, results, english)
        lines = [line for line in matrix.splitlines() if line.startswith('| [')]
        assert len(lines) == len(tasks)
        for task, line in zip(tasks, lines):
            cells = line.split(' | ')
            if task['id'] in reuse:
                assert ascend_reuse.reuse_label(reuse[task['id']], english) in cells[-1]
                assert all('Direct reuse' not in c and '直接复用' not in c for c in cells[1:3])
            else:
                assert 'Direct reuse' not in line and '直接复用' not in line
        assert ledger.count('](../support/ascend-direct-reuse.json)') == 20
        assert 'f7d97' in ledger
        assert all(vr.status(task['cases'], 'ascend') == 'unverified' for task in tasks)


def test_reuse_does_not_hide_a_new_failed_execution():
    tasks, results = inputs()
    task = copy.deepcopy(next(t for t in tasks if t['id'] == 'examples/train/grpo'))
    task['cases'][0]['backends']['ascend'] = {'status': 'failed', 'run_id': 'failed-ascend'}
    results = copy.deepcopy(results)
    results['official_runs'] = {'failed-ascend': {'backend': 'jittor', 'device': 'ascend', 'exit_code': 1, 'error': 'new regression failure'}}
    ledger = vr.validation([task], results, True)
    assert 'Direct reuse; new-repository tests pending' in ledger
    assert 'Failed' in ledger and 'new regression failure' in ledger


@pytest.mark.parametrize('change', ['acceptance', 'ownership'])
def test_reuse_rejects_false_acceptance_and_inherited_ownership(tmp_path, monkeypatch, change):
    (tmp_path / 'support').mkdir()
    for name in ('ascend-direct-reuse.json', 'legacy-ascend-review.json', 'tasks.json'):
        (tmp_path / 'support' / name).write_bytes((ROOT / 'support' / name).read_bytes())
    path = tmp_path / 'support/ascend-direct-reuse.json'
    plan = json.loads(path.read_text())
    if change == 'acceptance':
        plan['decisions'][0]['current_repository_acceptance'] = True
    else:
        plan['decisions'][0]['task_paths'].append('examples/infer/vllm')
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(ascend_reuse, 'ROOT', tmp_path)
    with pytest.raises(ValueError):
        ascend_reuse.load_reuse()
