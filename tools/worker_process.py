"""Own an official worker's OS process scope and close it before returning.

POSIX workers start a new session/process group; signals target that group,
never process names or all processes owned by a user. Windows workers start
suspended, enter a private kill-on-close Job Object, and resume only after
ownership succeeds. A failed containment setup never runs the worker.
"""
import os
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


def _linux_process(pid):
    try:
        with open('/proc/%d/stat' % pid, encoding='utf-8') as stream:
            text = stream.read()
        values = text[text.rfind(')') + 2:].split()
        return {'pid':pid, 'state':values[0], 'ppid':int(values[1]),
                'pgid':int(values[2]), 'sid':int(values[3]), 'start_ticks':int(values[19])}
    except (FileNotFoundError, ProcessLookupError):
        return None


class _PosixScope:
    name = 'posix-session-process-group'

    def __init__(self):
        self.process = None
        self.identity = None
        self.status_file = None
        self.status = None
        self.worker_returncode = None
        self.root_identity = None
        self.terminate_grace = 1.0

    def start(self, command, env, cwd):
        self.supervised = sys.platform.startswith('linux')
        if self.supervised:
            self.name = 'linux-private-subreaper-session'
            self.status_file = tempfile.TemporaryFile()
            supervisor = [sys.executable, str(Path(__file__).with_name('posix_worker.py')),
                          json.dumps(command), str(self.status_file.fileno()),
                          str(self.terminate_grace / 2), str(os.getpid())]
            self.process = subprocess.Popen(supervisor, env=env, cwd=cwd, start_new_session=True,
                                            pass_fds=(self.status_file.fileno(),))
        else:
            self.process = subprocess.Popen(command, env=env, cwd=cwd, start_new_session=True)
        self.identity = _linux_process(self.process.pid) if os.path.isdir('/proc') else None
        if self.supervised:
            from posix_worker import bind_process
            self.root_identity = bind_process(self.process.pid, self.identity)
            if self.root_identity is None:
                raise RuntimeError('Cannot bind original worker supervisor identity')
        return self.process

    def wait(self, timeout):
        # On Linux observe the root's exit without reaping it. Its reserved PID
        # prevents a new unrelated group from reusing the owned group ID before
        # cleanup. Popen.wait below reaps the root after scope closure.
        if hasattr(os, 'WNOWAIT') and os.path.isdir('/proc'):
            deadline = time.monotonic() + timeout
            while True:
                result = os.waitid(os.P_PID, self.process.pid,
                                   os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if result is not None:
                    code = result.si_status if result.si_code == os.CLD_EXITED else -result.si_status
                    self._read_status()
                    if self.supervised:
                        if code != 0 and self.status.get('launcher_exit_code') == 0:
                            raise RuntimeError('Supervisor exited abnormally after reporting success')
                        return self.status['launcher_exit_code']
                    return code
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(self.process.args, timeout)
                time.sleep(min(0.025, remaining))
        return self.process.wait(timeout=timeout)

    def members(self):
        if self.process is None:
            return []
        if self.supervised:
            from posix_worker import descendants, bound_live
            if not bound_live(self.root_identity):
                return []
            rows = descendants(self.process.pid, self.root_identity)
            if bound_live(self.root_identity):
                rows.append(self.root_identity)
            return sorted(row['pid'] for row in rows)
        try:
            os.killpg(self.process.pid, 0)
            return [self.process.pid]
        except ProcessLookupError:
            return []

    def terminate(self, force):
        if self.supervised:
            from posix_worker import descendants, signal_owned, bound_live
            if not bound_live(self.root_identity):
                return
            if force:
                # Stop the adopting supervisor and its descendants before
                # killing them: an active parent must not fork past the final
                # inventory and lose attribution when the supervisor exits.
                signal_owned(self.root_identity, signal.SIGSTOP)
                deadline = time.monotonic() + 1
                while True:
                    rows = descendants(self.process.pid, self.root_identity)
                    for row in rows:
                        signal_owned(row, signal.SIGSTOP)
                    if all(row['state'] in ('T','t') for row in rows):
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Owned descendants did not stop before hard cleanup')
                    time.sleep(0.01)
                for row in rows:
                    signal_owned(row, signal.SIGKILL)
                deadline = time.monotonic() + 3
                while descendants(self.process.pid, self.root_identity):
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Owned descendants remain live; supervisor retained')
                    time.sleep(0.01)
            signal_owned(self.root_identity, signal.SIGKILL if force else signal.SIGTERM)
            return
        try:
            os.killpg(self.process.pid, signal.SIGKILL if force else signal.SIGTERM)
        except ProcessLookupError:
            pass

    def close(self):
        try:
            if self.status_file is not None:
                self.status_file.close()
        finally:
            if self.root_identity is not None:
                self.root_identity.close()

    def _read_status(self):
        if not self.supervised:
            return
        self.status_file.seek(0)
        self.status = json.loads(self.status_file.read().decode('utf-8'))
        if not isinstance(self.status,dict) or type(self.status.get('launcher_exit_code')) is not int:
            raise ValueError('Malformed worker supervisor receipt')
        self.worker_returncode = self.status.get('worker_returncode')

    def receipt(self):
        if not self.supervised:
            return None
        self._read_status()
        return self.status


class _WindowsScope:
    name = 'windows-kill-on-close-job'

    def __init__(self):
        import ctypes
        from ctypes import wintypes as w
        self.c, self.w = ctypes, w
        self.k = ctypes.WinDLL('kernel32', use_last_error=True)
        self.process = None
        self.identity = None
        self.job = None
        self.handles = {}

        class BasicLimit(ctypes.Structure):
            _fields_ = [('PerProcessUserTimeLimit',ctypes.c_longlong),
                        ('PerJobUserTimeLimit',ctypes.c_longlong),('LimitFlags',w.DWORD),
                        ('MinimumWorkingSetSize',ctypes.c_size_t),('MaximumWorkingSetSize',ctypes.c_size_t),
                        ('ActiveProcessLimit',w.DWORD),('Affinity',ctypes.c_size_t),
                        ('PriorityClass',w.DWORD),('SchedulingClass',w.DWORD)]

        class IoCounters(ctypes.Structure):
            _fields_ = [(name,ctypes.c_ulonglong) for name in
                        ('ReadOperationCount','WriteOperationCount','OtherOperationCount',
                         'ReadTransferCount','WriteTransferCount','OtherTransferCount')]

        class ExtendedLimit(ctypes.Structure):
            _fields_ = [('BasicLimitInformation',BasicLimit),('IoInfo',IoCounters),
                        ('ProcessMemoryLimit',ctypes.c_size_t),('JobMemoryLimit',ctypes.c_size_t),
                        ('PeakProcessMemoryUsed',ctypes.c_size_t),('PeakJobMemoryUsed',ctypes.c_size_t)]

        class ThreadEntry(ctypes.Structure):
            _fields_ = [('dwSize',w.DWORD),('cntUsage',w.DWORD),('th32ThreadID',w.DWORD),
                        ('th32OwnerProcessID',w.DWORD),('tpBasePri',w.LONG),
                        ('tpDeltaPri',w.LONG),('dwFlags',w.DWORD)]

        self.ThreadEntry = ThreadEntry
        signatures = {
            'CreateJobObjectW':([ctypes.c_void_p,w.LPCWSTR],w.HANDLE),
            'SetInformationJobObject':([w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD],w.BOOL),
            'AssignProcessToJobObject':([w.HANDLE,w.HANDLE],w.BOOL),
            'QueryInformationJobObject':([w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD,ctypes.c_void_p],w.BOOL),
            'TerminateJobObject':([w.HANDLE,w.UINT],w.BOOL),
            'CloseHandle':([w.HANDLE],w.BOOL),
            'CreateToolhelp32Snapshot':([w.DWORD,w.DWORD],w.HANDLE),
            'Thread32First':([w.HANDLE,ctypes.POINTER(ThreadEntry)],w.BOOL),
            'Thread32Next':([w.HANDLE,ctypes.POINTER(ThreadEntry)],w.BOOL),
            'OpenThread':([w.DWORD,w.BOOL,w.DWORD],w.HANDLE),
            'ResumeThread':([w.HANDLE],w.DWORD),
            'OpenProcess':([w.DWORD,w.BOOL,w.DWORD],w.HANDLE),
            'WaitForSingleObject':([w.HANDLE,w.DWORD],w.DWORD),
            'GetProcessTimes':([w.HANDLE,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p],w.BOOL),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.k, name)
            function.argtypes, function.restype = arguments, result
        self.job = self.k.CreateJobObjectW(None, None)
        if not self.job:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimit()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.k.SetInformationJobObject(self.job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def start(self, command, env, cwd):
        # CREATE_SUSPENDED closes the Popen/AssignProcessToJobObject race.
        self.process = subprocess.Popen(command, env=env, cwd=cwd,
            creationflags=0x00000004 | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
        if not self.k.AssignProcessToJobObject(self.job, int(self.process._handle)):
            raise self.c.WinError(self.c.get_last_error())
        times = [self.c.c_ulonglong() for _ in range(4)]
        if not self.k.GetProcessTimes(int(self.process._handle), *[self.c.byref(value) for value in times]):
            raise self.c.WinError(self.c.get_last_error())
        self.identity = {'pid':self.process.pid, 'creation_filetime':times[0].value}
        self._resume_owned_threads()
        return self.process

    def _resume_owned_threads(self):
        snapshot = self.k.CreateToolhelp32Snapshot(4, 0)  # TH32CS_SNAPTHREAD
        if snapshot == self.c.c_void_p(-1).value:
            raise self.c.WinError(self.c.get_last_error())
        found = False
        try:
            row = self.ThreadEntry()
            row.dwSize = self.c.sizeof(row)
            available = self.k.Thread32First(snapshot, self.c.byref(row))
            while available:
                if row.th32OwnerProcessID == self.process.pid:
                    thread = self.k.OpenThread(2, False, row.th32ThreadID)  # THREAD_SUSPEND_RESUME
                    if not thread:
                        raise self.c.WinError(self.c.get_last_error())
                    try:
                        previous = self.k.ResumeThread(thread)
                        if previous == 0xffffffff:
                            raise self.c.WinError(self.c.get_last_error())
                        found |= previous > 0
                    finally:
                        self.k.CloseHandle(thread)
                available = self.k.Thread32Next(snapshot, self.c.byref(row))
            if self.c.get_last_error() not in (0, 18):  # ERROR_NO_MORE_FILES
                raise self.c.WinError(self.c.get_last_error())
        finally:
            self.k.CloseHandle(snapshot)
        if not found:
            raise RuntimeError('No suspended worker thread was resumed')

    def wait(self, timeout):
        return self.process.wait(timeout=timeout)

    def members(self):
        capacity = 16
        while True:
            payload = self.c.create_string_buffer(8 + capacity * self.c.sizeof(self.c.c_size_t))
            if self.k.QueryInformationJobObject(self.job, 3, payload, len(payload), None):
                count = self.w.DWORD.from_buffer(payload, 4).value
                values = (self.c.c_size_t * count).from_buffer(payload, 8)
                for pid in values:
                    if int(pid) in self.handles:
                        continue
                    handle = self.k.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
                    if not handle:
                        if self.c.get_last_error() == 87:  # process already exited
                            continue
                        raise self.c.WinError(self.c.get_last_error())
                    self.handles[int(pid)] = handle
                # Job membership can disappear before a terminated process
                # handle becomes signaled. Keep owned handles until actual
                # termination, rather than mistaking an empty job list for it.
                active = []
                for pid, handle in self.handles.items():
                    state = self.k.WaitForSingleObject(handle, 0)
                    if state == 258:
                        active.append(pid)
                    elif state != 0:
                        raise self.c.WinError(self.c.get_last_error())
                return sorted(active)
            if self.c.get_last_error() != 234:  # ERROR_MORE_DATA
                raise self.c.WinError(self.c.get_last_error())
            capacity *= 2

    def terminate(self, force):
        if not self.k.TerminateJobObject(self.job, 1):
            raise self.c.WinError(self.c.get_last_error())

    def close(self):
        if self.job is not None:
            handle, self.job = self.job, None
            if not self.k.CloseHandle(handle):
                raise self.c.WinError(self.c.get_last_error())
        for handle in self.handles.values():
            self.k.CloseHandle(handle)
        self.handles.clear()


def _wait_empty(scope, seconds):
    deadline = time.monotonic() + seconds
    while True:
        members = scope.members()
        if not members or time.monotonic() >= deadline:
            return members
        time.sleep(0.025)


def run_worker(command, *, env, cwd, timeout, terminate_grace=1.0, kill_grace=5.0):
    """Return a closed launch receipt; every timeout/error remains nonzero.

    No framework is imported. Raw worker output/receipts remain the caller's
    responsibility. Linux adds a private subreaper so descendants remain owned
    even if they create another session or outlive their intermediate parents.
    """
    scope = None
    code, worker_code, error, error_type = 1, None, None, None
    control = {'scope':None, 'root_pid':None, 'root_identity':None,
               'members_before_cleanup':[], 'remaining_pids':[], 'actions':[],
               'closed':False, 'cleanup_errors':[]}
    try:
        scope = _WindowsScope() if os.name == 'nt' else _PosixScope()
        scope.terminate_grace = terminate_grace
        control['scope'] = scope.name
        process = scope.start(command, env, cwd)
        control.update(scope=scope.name, root_pid=process.pid, root_identity=scope.identity)
        try:
            code = scope.wait(timeout)
            worker_code = getattr(scope,'worker_returncode',code)
            if isinstance(scope,_PosixScope) and scope.status is not None:
                error, error_type = scope.status.get('error'), scope.status.get('error_type')
        except subprocess.TimeoutExpired:
            code, error_type = 124, 'TimeoutExpired'
            error = 'Official test worker exceeded its declared wall-clock limit'
        except KeyboardInterrupt:
            code, error_type, error = 130, 'KeyboardInterrupt', 'Official test launcher interrupted'
        members = scope.members()
        if worker_code is not None and members:
            # Windows venv launcher processes may exit milliseconds before
            # their interpreter handles signal. Allow that normal exit drain;
            # persistent descendants still fail and are forcibly closed.
            members = _wait_empty(scope, min(terminate_grace, 0.25))
        control['members_before_cleanup'] = members
        if members and code == 0:
            code, error_type = 1, 'UnclosedWorkerProcesses'
            error = 'Worker exited with live descendants in its owned process scope'
    except (Exception, KeyboardInterrupt) as failure:
        code = 130 if isinstance(failure, KeyboardInterrupt) else 1
        error, error_type = str(failure), type(failure).__name__
    finally:
        if scope is not None:
            process = scope.process
            if process is not None:
                control.update(root_pid=process.pid, root_identity=scope.identity)
                try:
                    members = scope.members()
                    control['members_before_cleanup'] = sorted(set(control['members_before_cleanup']) | set(members))
                    if members:
                        scope.terminate(False)
                        control['actions'].append('TerminateJobObject' if os.name == 'nt' else 'SIGTERM owned supervisor/process group')
                        grace = max(terminate_grace, 0.5) if isinstance(scope,_PosixScope) and scope.supervised else terminate_grace
                        members = _wait_empty(scope, grace)
                    if members:
                        scope.terminate(True)
                        control['actions'].append('TerminateJobObject' if os.name == 'nt' else 'SIGKILL owned process tree/group')
                        members = _wait_empty(scope, kill_grace)
                    control['remaining_pids'] = members
                    # Containment setup may fail before a suspended Windows
                    # process has entered the job. Its Popen handle still owns
                    # exactly that root, so terminate it without running it.
                    if process.returncode is None:
                        try:
                            root_code = process.wait(timeout=0 if not members else kill_grace)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            root_code = process.wait(timeout=kill_grace)
                        if not (isinstance(scope,_PosixScope) and scope.supervised):
                            worker_code = root_code
                    control['closed'] = not members and process.returncode is not None
                    if isinstance(scope,_PosixScope) and scope.supervised:
                        control['supervisor_process_exit_code'] = process.returncode
                        status = scope.receipt()
                        control['supervisor_receipt'] = status
                        worker_code = status.get('worker_returncode')
                        control['worker_pid'] = status.get('worker_pid')
                        control['members_before_cleanup'] = sorted(set(control['members_before_cleanup']) |
                                                                  set(status['members_before_cleanup']))
                        if not status.get('closed'):
                            control['closed'] = False
                            control['remaining_pids'] = status.get('remaining_pids',[])
                except (Exception, KeyboardInterrupt) as failure:
                    control['cleanup_errors'].append({'error_type':type(failure).__name__, 'error':str(failure)})
                    # A failed inventory must not prevent the owned OS scope
                    # from receiving a hard stop. Closure remains unverified.
                    try:
                        scope.terminate(True)
                        control['actions'].append('hard stop after cleanup error')
                        process.wait(timeout=kill_grace)
                    except (Exception, KeyboardInterrupt) as secondary:
                        control['cleanup_errors'].append({'error_type':type(secondary).__name__, 'error':str(secondary)})
                finally:
                    try:
                        scope.close()
                    except Exception as failure:
                        control['cleanup_errors'].append({'error_type':type(failure).__name__, 'error':str(failure)})
            else:
                try:
                    scope.close()
                    control['closed'] = True
                except Exception as failure:
                    control['cleanup_errors'].append({'error_type':type(failure).__name__, 'error':str(failure)})
        if (not control['closed'] or control['cleanup_errors']) and code == 0:
            code, error_type, error = 1, 'ProcessCleanupError', 'Worker process scope could not be closed'
    return {'returncode':code, 'worker_process_exit_code':worker_code,
            'error':error, 'error_type':error_type, 'process_control':control}
