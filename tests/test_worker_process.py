"""Real owned process trees must close without touching an unrelated sentinel."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

import worker_process as process
from _installation_receipts import host_installation_receipt

FIXTURE = Path(__file__).with_name('_process_tree_fixture.py')


def command(directory, mode='hang', ignore=False, receipt=None, detached=False, installation_receipt=None):
    values = [sys.executable, str(FIXTURE), '--role', 'root', '--directory', str(directory), '--mode', mode]
    if ignore:
        values.append('--ignore-term')
    if receipt:
        values += ['--receipt', str(receipt)]
    if installation_receipt:
        values += ['--installation-receipt', str(installation_receipt)]
    if detached:
        values.append('--detached')
    return values


def identities(directory):
    return [json.loads((directory/(name+'.json')).read_text(encoding='utf-8'))
            for name in ('root','child','grandchild')]


def alive(row):
    if os.name != 'nt':
        current = process._linux_process(row['pid'])
        return bool(current and current['start_ticks'] == row['start_ticks'] and current['state'] not in ('Z','X'))
    import ctypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] * 5
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p,ctypes.c_ulong]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000 | 0x1000, False, row['pid'])
    if not handle:
        if ctypes.get_last_error() == 87:
            return False
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        values = [ctypes.c_ulonglong() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *[ctypes.byref(value) for value in values]):
            raise ctypes.WinError(ctypes.get_last_error())
        if values[0].value != row['creation_filetime']:
            return False  # PID reused; the original process is gone.
        return kernel.WaitForSingleObject(handle, 0) == 258
    finally:
        kernel.CloseHandle(handle)


def assert_closed(record, directory):
    rows = identities(directory)
    assert len({row['pid'] for row in rows}) == 3
    assert all(not alive(row) for row in rows)
    assert record['process_control']['closed'] is True, record['process_control']
    assert record['process_control']['remaining_pids'] == []
    assert not record['process_control']['cleanup_errors']


@pytest.fixture
def sentinel():
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], creationflags=flags)
    try:
        yield child
        assert child.poll() is None, 'Owned worker cleanup killed an unrelated process'
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)


def test_real_timeout_closes_worker_child_and_grandchild(tmp_path, sentinel):
    record = process.run_worker(command(tmp_path), env=os.environ.copy(), cwd=tmp_path,
                                timeout=3, terminate_grace=0.15)
    assert record['returncode'] == 124
    assert record['error_type'] == 'TimeoutExpired'
    assert_closed(record, tmp_path)
    assert sentinel.poll() is None


@pytest.mark.skipif(os.name == 'nt', reason='Windows jobs terminate directly; POSIX has a TERM/KILL escalation')
def test_real_term_ignoring_tree_is_killed(tmp_path, sentinel):
    record = process.run_worker(command(tmp_path, ignore=True), env=os.environ.copy(), cwd=tmp_path,
                                timeout=3, terminate_grace=0.1)
    assert record['returncode'] == 124
    assert 'SIGKILL owned descendants via pidfd' in record['process_control']['supervisor_receipt']['actions']
    assert_closed(record, tmp_path)


@pytest.mark.parametrize('mode,expected', [('leave',1),('crash',7)])
def test_real_root_exit_still_closes_descendants(tmp_path, sentinel, mode, expected):
    record = process.run_worker(command(tmp_path, mode), env=os.environ.copy(), cwd=tmp_path, timeout=8,
                                terminate_grace=0.15)
    assert record['returncode'] == expected
    assert record['worker_process_exit_code'] == (0 if mode == 'leave' else 7)
    if mode == 'leave':
        assert record['error_type'] == 'UnclosedWorkerProcesses'
    assert_closed(record, tmp_path)


def test_keyboard_interrupt_closes_real_tree(tmp_path, sentinel, monkeypatch):
    scope = process._WindowsScope if os.name == 'nt' else process._PosixScope

    def interrupt(self, timeout):
        deadline = time.monotonic() + 10
        while not (tmp_path/'grandchild.json').is_file():
            if time.monotonic() >= deadline:
                raise AssertionError('Fixture grandchild never started')
            time.sleep(0.01)
        raise KeyboardInterrupt()

    monkeypatch.setattr(scope, 'wait', interrupt)
    record = process.run_worker(command(tmp_path), env=os.environ.copy(), cwd=tmp_path, timeout=10,
                                terminate_grace=0.15)
    assert record['returncode'] == 130
    assert record['error_type'] == 'KeyboardInterrupt'
    assert_closed(record, tmp_path)


def test_spawn_error_is_failure_without_unsupervised_fallback(tmp_path):
    record = process.run_worker([str(tmp_path/'does-not-exist')], env=os.environ.copy(), cwd=tmp_path, timeout=1)
    assert record['returncode'] != 0
    assert record['worker_process_exit_code'] is None
    assert record['error_type'] in ('FileNotFoundError','OSError')


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux private subreaper exit drain')
def test_linux_worker_exit_allows_natural_child_pipe_cleanup(tmp_path, sentinel):
    worker = r'''
import os
import subprocess
import sys

child_code = (
    "import pathlib, sys, time; print('ready', flush=True); "
    "sys.stdin.read(); time.sleep(0.15); pathlib.Path('child-finished').touch()"
)
child = subprocess.Popen(
    [sys.executable, '-c', child_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
)
assert child.stdout.readline() == b'ready\n'
os._exit(0)
'''
    record = process.run_worker(
        [sys.executable, '-c', worker], env=os.environ.copy(), cwd=tmp_path,
        timeout=5, terminate_grace=2,
    )
    assert record['returncode'] == record['worker_process_exit_code'] == 0
    assert (tmp_path / 'child-finished').is_file()
    assert record['process_control']['closed'] is True
    assert not record['process_control']['supervisor_receipt']['actions']


def test_simple_real_worker_success_has_closed_scope(tmp_path, sentinel):
    record = process.run_worker([sys.executable,'-c','pass'], env=os.environ.copy(), cwd=tmp_path, timeout=5)
    assert record['returncode'] == record['worker_process_exit_code'] == 0
    assert record['process_control']['closed'] is True, record['process_control']
    assert record['process_control']['remaining_pids'] == []


def test_os_terminated_controller_still_closes_owned_worker_tree(tmp_path,sentinel):
    code = '''import json,os,sys
from pathlib import Path
import worker_process as process
scope = process._WindowsScope if os.name == 'nt' else process._PosixScope
original = scope.start
def start(self,*args):
    result = original(self,*args)
    Path(sys.argv[1],'scope.json').write_text(json.dumps(self.identity))
    return result
scope.start = start
record = process.run_worker(json.loads(sys.argv[2]),env=os.environ.copy(),cwd=sys.argv[1],timeout=90)
Path(sys.argv[1],'controller-result.json').write_text(json.dumps(record))
'''
    env=dict(os.environ,PYTHONPATH=str(Path(process.__file__).parent))
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    owner=subprocess.Popen([getattr(sys,'_base_executable',sys.executable),'-c',code,str(tmp_path),json.dumps(command(tmp_path,detached=True))],
                           env=env,creationflags=flags)
    rows=[]
    try:
        deadline=time.monotonic()+10
        while not (tmp_path/'grandchild.json').exists():
            assert owner.poll() is None
            if time.monotonic() >= deadline:
                raise AssertionError('Controller fixture did not start')
            time.sleep(0.01)
        rows=identities(tmp_path)
        owner.terminate()
        assert owner.wait(timeout=5) != 0
        deadline=time.monotonic()+8
        while any(alive(row) for row in rows) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert all(not alive(row) for row in rows)
        assert not (tmp_path/'controller-result.json').exists()
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=5)
        if sys.platform.startswith('linux'):
            # Failure cleanup targets only identities created by this fixture.
            from posix_worker import signal_owned, bind_process
            import signal
            for row in rows:
                if alive(row):
                    lease=bind_process(row['pid'],row)
                    if lease is not None:
                        try:
                            signal_owned(lease,signal.SIGKILL)
                        finally:
                            lease.close()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux subreaper and detached sessions')
@pytest.mark.parametrize('mode', ['hang','leave'])
def test_detached_descendants_stay_owned_after_parent_exit(tmp_path,sentinel,mode):
    record = process.run_worker(command(tmp_path,mode,detached=True), env=os.environ.copy(),
                                cwd=tmp_path, timeout=3, terminate_grace=0.15)
    assert record['returncode'] == (124 if mode == 'hang' else 1)
    rows = identities(tmp_path)
    assert len({row['sid'] for row in rows}) == 3
    assert_closed(record,tmp_path)


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux private supervisor failure')
def test_unresponsive_supervisor_is_hard_stopped_with_owned_tree(tmp_path,sentinel,monkeypatch):
    def wait(self, timeout):
        deadline = time.monotonic() + 10
        while not (tmp_path/'grandchild.json').is_file():
            if time.monotonic() >= deadline:
                raise AssertionError('Fixture did not start')
            time.sleep(0.01)
        from posix_worker import signal_owned
        import signal
        signal_owned(self.root_identity, signal.SIGSTOP)
        raise RuntimeError('Supervisor became unresponsive')

    monkeypatch.setattr(process._PosixScope,'wait',wait)
    record = process.run_worker(command(tmp_path,detached=True), env=os.environ.copy(),
                                cwd=tmp_path,timeout=3,terminate_grace=0.1)
    assert record['returncode'] != 0
    assert record['error_type'] == 'RuntimeError'
    assert all(not alive(row) for row in identities(tmp_path))
    assert record['process_control']['supervisor_process_exit_code'] == -9 or record['process_control']['cleanup_errors']
    # The abruptly killed supervisor cannot produce a valid final receipt;
    # closure is not silently promoted to verified process evidence.
    assert record['process_control']['closed'] is False or record['process_control']['cleanup_errors']


def test_native_subprocess_timeout_really_leaves_descendants(tmp_path,sentinel):
    old = tmp_path/'old_launcher.py'
    observed = tmp_path/'old-timeout.json'
    old.write_text('import json,subprocess,sys,time\nfrom pathlib import Path\n'
                   'try:\n subprocess.run(json.loads(sys.argv[1]),timeout=1)\n'
                   'except subprocess.TimeoutExpired:\n Path(sys.argv[2]).write_text("{\\"timed_out\\":true}")\n'
                   'time.sleep(120)\n',encoding='utf-8')
    scope = process._WindowsScope() if os.name == 'nt' else process._PosixScope()
    try:
        scope.start([sys.executable,str(old),json.dumps(command(tmp_path)),str(observed)],
                    os.environ.copy(),tmp_path)
        deadline = time.monotonic() + 10
        while not observed.is_file():
            if time.monotonic() >= deadline:
                raise AssertionError('Original subprocess.run did not report timeout')
            time.sleep(0.01)
        rows = identities(tmp_path)
        assert alive(rows[1]) and alive(rows[2])
        observed.write_text(json.dumps({'timed_out':True,'original_behavior':'direct worker killed; descendants still alive',
                                       'live_child':rows[1],'live_grandchild':rows[2]}),encoding='utf-8')
    finally:
        # The old behavior is tested inside an independently owned outer
        # scope, so its intentionally leaked processes cannot escape the test.
        scope.members()
        scope.terminate(False)
        remaining = process._wait_empty(scope,2)
        if remaining:
            scope.terminate(True)
            assert not process._wait_empty(scope,5)
        scope.process.wait(timeout=5)
        scope.close()


@pytest.mark.parametrize('mode,expected', [('hang',124),('leave',1),('crash',7)])
def test_real_parent_failure_preserves_worker_receipt_identity(tmp_path,sentinel,monkeypatch,mode,expected):
    import hashlib
    import run_upstream_tests as runner
    output = tmp_path/'parent.json'
    markers = tmp_path/'processes'
    real = process.run_worker
    installation = tmp_path/'host-installation.json'
    installation.write_bytes(json.dumps(host_installation_receipt(tmp_path)).encode())

    def launch(original, **kwargs):
        receipt = Path(json.loads(original[-1])[2])
        return real(command(markers,mode,receipt=receipt,installation_receipt=installation), **kwargs)

    monkeypatch.setattr(runner,'run_worker',launch)
    monkeypatch.setattr(runner.sys,'argv',['runner','--backend','torch','--device','cpu','--timeout','3',
        '--node','tests/utils/test_teacher_advantage.py','--output',str(output)])
    assert runner.main() == expected
    final = json.loads(output.read_text(encoding='utf-8'))
    assert final['exit_code'] == final['launcher_exit_code'] == expected
    assert final['worker_reported_exit_code'] == 0
    child = Path(final['worker_receipt']['path'])
    payload = child.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == final['worker_receipt']['sha256']
    assert json.loads(payload)['exit_code'] == 0
    assert json.loads(payload)['numerical_support'] is False
    assert_closed({'process_control':final['process_control']},markers)


@pytest.mark.skipif(os.name != 'nt', reason='Windows containment setup')
def test_windows_assignment_failure_never_resumes_worker(tmp_path, monkeypatch):
    scope = process._WindowsScope()
    monkeypatch.setattr(scope.k, 'AssignProcessToJobObject', lambda *_:False)
    monkeypatch.setattr(process, '_WindowsScope', lambda:scope)
    marker = tmp_path/'must-not-run'
    record = process.run_worker([sys.executable,'-c',
        'from pathlib import Path; Path(%r).write_text("ran")' % str(marker)],
        env=os.environ.copy(), cwd=tmp_path, timeout=2)
    assert record['returncode'] != 0
    assert not marker.exists()
    assert record['process_control']['closed'] is True
    assert scope.process.poll() is not None
