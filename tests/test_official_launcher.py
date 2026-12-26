"""A native worker crash or timeout must leave failure evidence, never a pass."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_upstream_tests as runner
from _installation_receipts import host_installation_receipt


def configure(monkeypatch, tmp_path, behavior):
    output=tmp_path/'official.json'
    monkeypatch.setattr(runner.sys,'argv',['runner','--backend','torch','--device','ascend',
        '--node','tests/utils/test_teacher_advantage.py','--output',str(output)])
    def execute(command, **kwargs):
        worker_output=Path(json.loads(command[-1])[2])
        result=behavior(command,worker_output,kwargs)
        return {'returncode':result.returncode, 'worker_process_exit_code':result.returncode,
                'error':None, 'error_type':None, 'process_control':{'closed':True}}
    monkeypatch.setattr(runner,'run_worker',execute)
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
        receipt=host_installation_receipt(tmp_path,device='ascend')
        worker_output.write_text(json.dumps(dict(receipt,kind='official-tests',exit_code=0)),encoding='utf-8')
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


@pytest.mark.parametrize('failure,code', [(OSError('cannot start worker'),1), (KeyboardInterrupt(),130)])
def test_parent_exception_writes_failure_receipt(monkeypatch,tmp_path,failure,code):
    def reject(*_):
        raise failure
    output=configure(monkeypatch,tmp_path,reject)
    assert runner.main()==code
    record=json.loads(output.read_text(encoding='utf-8'))
    assert record['launcher_exit_code']==record['exit_code']==code
    assert record['launcher_error_type']==type(failure).__name__
    assert record['missing_worker_receipt'] is True


@pytest.mark.parametrize('node',['tests/utils/test_teacher_advantage.py','tests/megatron/test_ray_gkd.py'])
def test_temporary_tree_cleanup_error_cannot_remove_final_receipt(monkeypatch,tmp_path,node):
    original=runner.tempfile.TemporaryDirectory

    class BrokenCleanup(original):
        def __exit__(self,*args):
            super().__exit__(*args)
            raise OSError('temporary cleanup failed')

    def success(command,worker_output,kwargs):
        receipt=host_installation_receipt(tmp_path)
        worker_output.write_text(json.dumps(dict(receipt,kind='official-tests',exit_code=0)),encoding='utf-8')
        return SimpleNamespace(returncode=0)

    output=configure(monkeypatch,tmp_path,success)
    monkeypatch.setattr(runner.sys,'argv',['runner','--backend','torch','--device','cpu',
        '--node',node,'--output',str(output)])
    monkeypatch.setattr(runner.tempfile,'TemporaryDirectory',BrokenCleanup)
    assert runner.main()==1
    record=json.loads(output.read_text(encoding='utf-8'))
    assert record['launcher_exit_code']==record['exit_code']==1
    assert record['worker_reported_exit_code']==0
    assert record['launcher_error_type']=='OSError'
    assert 'cleanup failed' in record['launcher_error']


def test_measurement_identity_includes_process_supervision_sources(monkeypatch,tmp_path):
    def stop_before_runtime():
        raise RuntimeError('host-only stop before framework runtime')

    monkeypatch.setattr(runner,'check',stop_before_runtime)
    output=tmp_path/'failed-worker.json'
    with pytest.raises(RuntimeError,match='host-only stop'):
        runner.execute('torch','cpu',output,['tests/utils/test_teacher_advantage.py'])
    record=json.loads(output.read_text(encoding='utf-8'))
    for name in ('tools/worker_process.py','tools/posix_worker.py'):
        assert record['measurement_source_sha256'][name] == hashlib.sha256((runner.ROOT/name).read_bytes()).hexdigest()
    assert record['exit_code'] != 0


def test_success_without_any_installation_guard_fields_is_rejected(monkeypatch,tmp_path):
    def incomplete(command,worker_output,kwargs):
        worker_output.write_text(json.dumps({'kind':'official-tests','exit_code':0,
            'reports':[{'when':'call','outcome':'passed'}]}),encoding='utf-8')
        return SimpleNamespace(returncode=0)
    output=configure(monkeypatch,tmp_path,incomplete)
    assert runner.main()==1
    record=json.loads(output.read_text(encoding='utf-8'))
    assert record['worker_process_exit_code']==record['worker_reported_exit_code']==0
    assert record['exit_code']==record['launcher_exit_code']==1
    assert 'installation identity' in record['worker_receipt_error']
    assert record['reports'][0]['outcome']=='passed'
    raw=Path(record['worker_receipt']['path']).read_bytes()
    assert record['worker_receipt']['sha256']==hashlib.sha256(raw).hexdigest()
    assert json.loads(raw)['exit_code']==0
