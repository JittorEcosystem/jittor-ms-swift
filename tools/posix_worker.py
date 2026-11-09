"""Linux worker supervisor: adopt orphan descendants, including new sessions.

This private process has no children except the worker tree. Subreaper adoption
keeps detached UI/model children attributable after intermediate parents exit.
Signals use pidfds and recorded process identities, never names or user-wide
matching. The status descriptor is not inherited by the actual test worker.
"""
import ctypes
import json
import os
import platform
import signal
import subprocess
import sys
import time


def _pidfd_syscall(number, *arguments):
    # Some CPython/glibc builds on a pidfd-capable kernel expose neither
    # wrapper. These Linux 64-bit ABIs share the two verified syscall numbers.
    if sys.platform != 'linux' or platform.machine().lower() not in ('x86_64','amd64','aarch64','arm64'):
        raise RuntimeError('No verified pidfd syscall ABI for this platform')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *arguments)
    if result == -1:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return result


def pidfd_open(pid):
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid, 0)
    return _pidfd_syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))


def pidfd_send_signal(descriptor, sig):
    if hasattr(signal, 'pidfd_send_signal'):
        return signal.pidfd_send_signal(descriptor, sig)
    return _pidfd_syscall(424, ctypes.c_int(descriptor), ctypes.c_int(sig),
                          ctypes.c_void_p(), ctypes.c_uint(0))


def process_row(pid):
    try:
        with open('/proc/%d/stat' % pid, encoding='utf-8') as stream:
            text = stream.read()
        fields = text[text.rfind(')')+2:].split()
        return {'pid':pid, 'state':fields[0], 'ppid':int(fields[1]),
                'pgid':int(fields[2]), 'sid':int(fields[3]), 'start_ticks':int(fields[19])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def descendants(root):
    # Follow only the kernel child lists of this private supervisor's tree.
    # All thread child lists matter: a loader thread can fork a process too.
    rows, pending = {}, [root]
    while pending:
        parent = pending.pop()
        try:
            threads = os.listdir('/proc/%d/task' % parent)
        except (FileNotFoundError, ProcessLookupError):
            continue
        for thread in threads:
            try:
                with open('/proc/%d/task/%s/children' % (parent,thread), encoding='ascii') as stream:
                    children = [int(value) for value in stream.read().split()]
            except (FileNotFoundError, ProcessLookupError):
                continue
            for pid in children:
                if pid in rows:
                    continue
                row = process_row(pid)
                if row is not None and row['ppid'] in (parent,root):
                    rows[pid] = row
                    pending.append(pid)
    return [row for pid,row in sorted(rows.items()) if row['state'] not in ('Z','X')]


def signal_owned(row, sig):
    try:
        descriptor = pidfd_open(row['pid'])
    except ProcessLookupError:
        return
    try:
        current = process_row(row['pid'])
        if current is None or current['start_ticks'] != row['start_ticks']:
            return
        try:
            pidfd_send_signal(descriptor, sig)
        except ProcessLookupError:
            pass
    finally:
        os.close(descriptor)


def supervise(command, descriptor, grace, owner_pid):
    status = {'worker_pid':None, 'worker_returncode':None, 'launcher_exit_code':1,
              'error':None, 'error_type':None, 'closed':False,
              'members_before_cleanup':[], 'remaining_pids':[], 'actions':[],
              'supervisor_pid':os.getpid(), 'owner_pid':owner_pid}
    worker = None
    stopped = []

    def stop(sig, frame):
        stopped.append(sig)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        # Check kernel capability before the worker can create descendants.
        probe = pidfd_open(os.getpid())
        try:
            pidfd_send_signal(probe, 0)
        finally:
            os.close(probe)
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), 'Cannot monitor controller death')
        if os.getppid() != owner_pid:
            raise InterruptedError('Controller exited before worker containment was established')
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), 'Cannot establish private child subreaper')
        if stopped:
            raise InterruptedError('Supervisor interrupted before worker start')
        worker = subprocess.Popen(command, close_fds=True)
        status['worker_pid'] = worker.pid
        while worker.poll() is None and not stopped:
            time.sleep(0.02)
        status['worker_returncode'] = worker.poll()
        members = descendants(os.getpid())
        status['members_before_cleanup'] = [row['pid'] for row in members]
        if stopped:
            status.update(error='Worker supervisor interrupted', error_type='SupervisorInterrupted')
        elif members and worker.returncode == 0:
            # Brief venv/exit drains are observed before this supervisor is
            # needed on Windows; on Linux these are actual worker children.
            status.update(error='Worker exited with live descendants', error_type='UnclosedWorkerProcesses')
        else:
            status['launcher_exit_code'] = worker.returncode
    except BaseException as error:
        status.update(error=str(error), error_type=type(error).__name__)
    finally:
        try:
            members = descendants(os.getpid())
            status['members_before_cleanup'] = sorted(set(status['members_before_cleanup']) |
                                                      {row['pid'] for row in members})
            if members:
                for row in members:
                    signal_owned(row, signal.SIGTERM)
                status['actions'].append('SIGTERM owned descendants via pidfd')
                deadline = time.monotonic() + grace
                while time.monotonic() < deadline and descendants(os.getpid()):
                    if worker is not None:
                        worker.poll()
                    time.sleep(0.01)
            deadline = time.monotonic() + 3
            while True:
                members = descendants(os.getpid())
                if not members or time.monotonic() >= deadline:
                    break
                for row in members:
                    signal_owned(row, signal.SIGKILL)
                if 'SIGKILL owned descendants via pidfd' not in status['actions']:
                    status['actions'].append('SIGKILL owned descendants via pidfd')
                if worker is not None:
                    worker.poll()
                time.sleep(0.01)
            if worker is not None:
                status['worker_returncode'] = worker.poll()
            status['remaining_pids'] = [row['pid'] for row in descendants(os.getpid())]
            status['closed'] = not status['remaining_pids'] and (worker is None or worker.returncode is not None)
            if worker is None or worker.returncode is not None:
                while True:
                    try:
                        if os.waitpid(-1, os.WNOHANG)[0] == 0:
                            break
                    except ChildProcessError:
                        break
            if not status['closed']:
                status.update(launcher_exit_code=1, error='Owned descendants could not be closed', error_type='ProcessCleanupError')
        except BaseException as error:
            status.update(closed=False, launcher_exit_code=1, error=str(error), error_type=type(error).__name__)
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(status, stream)
            stream.write('\n')
    return 0 if status['launcher_exit_code'] == 0 and status['closed'] else 1


if __name__ == '__main__':
    raise SystemExit(supervise(json.loads(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])))
