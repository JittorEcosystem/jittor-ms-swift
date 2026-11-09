"""A native worker crash or timeout must leave failure evidence, never a pass."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_upstream_tests as runner


def configure(monkeypatch, tmp_path, behavior):
    output=tmp_path/'official.json'
    monkeypatch.setattr(runner.sys,'argv',['runner','--backend','torch','--device','ascend',
        '--node','tests/utils/test_teacher_advantage.py','--output',str(output)])
    def execute(command, **kwargs):
        worker_output=Path(json.loads(command[-1])[2])
        return behavior(command,worker_output,kwargs)
    monkeypatch.setattr(runner.subprocess,'run',execute)
    return output


def test_zero_process_exit_without_worker_receipt_is_not_success(monkeypatch,tmp_path):
    output=configure(monkeypatch,tmp_path,lambda *_:SimpleNamespace(returncode=0))
    assert runner.main()!=0
    record=json.loads(output.read_text(encoding='utf-8'))
    assert record['missing_worker_receipt'] is True
    assert record['selected_file_count']==1
    assert record['file_collection']['tests/utils/test_teacher_advantage.py']['execution']=='not_executed'


def test_native_exit_crash_overrides_a_worker_reported_pass(monkeypatch,tmp_path):
    def crash(command,worker_output,kwargs):
        worker_output.write_text(json.dumps({'kind':'official-tests','exit_code':0}),encoding='utf-8')
        return SimpleNamespace(returncode=-11)
    output=configure(monkeypatch,tmp_path,crash)
    assert runner.main()==-11
    record=json.loads(output.read_text(encoding='utf-8'))
    assert record['exit_code']==record['launcher_exit_code']==-11
    assert record['worker_reported_exit_code']==0
    child=Path(record['worker_receipt']['path'])
    assert hashlib.sha256(child.read_bytes()).hexdigest()==record['worker_receipt']['sha256']
    assert json.loads(child.read_text())['exit_code']==0  # original worker receipt is retained


def test_worker_timeout_is_a_recorded_failure(monkeypatch,tmp_path):
    def timeout(command,worker_output,kwargs):
        raise runner.subprocess.TimeoutExpired(command,kwargs['timeout'])
    output=configure(monkeypatch,tmp_path,timeout)
    assert runner.main()==124
    record=json.loads(output.read_text(encoding='utf-8'))
    assert record['exit_code']==124 and 'wall-clock' in record['launcher_error']
    assert record['missing_worker_receipt'] is True


def test_worker_cannot_return_non_object_evidence(monkeypatch,tmp_path):
    def invalid(command,worker_output,kwargs):
        worker_output.write_text('[]',encoding='utf-8')
        return SimpleNamespace(returncode=0)
    output=configure(monkeypatch,tmp_path,invalid)
    assert runner.main()!=0
    assert 'object' in json.loads(output.read_text(encoding='utf-8'))['worker_receipt_error']
