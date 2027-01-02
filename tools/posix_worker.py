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
import select
import signal
import subprocess
import sys
import time
import weakref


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


class ProcessIdentity(dict):
    """A snapshot bound to its original pidfd, never a reusable numeric PID."""
    def __init__(self, row, descriptor):
        super().__init__(row)
        self.descriptor = descriptor
        self._release = weakref.finalize(self, os.close, descriptor)

    def close(self):
        self._release()


def _same_identity(left, right):
    return bool(left and right and left['pid'] == right['pid']
                and left['start_ticks'] == right['start_ticks'])


def bind_process(pid, expected=None):
    before = process_row(pid)
    if before is None or (expected is not None and not _same_identity(before, expected)):
        return None
    try:
        descriptor = pidfd_open(pid)
    except ProcessLookupError:
        return None
    row = ProcessIdentity(before, descriptor)
    if not _same_identity(row, process_row(pid)):
        row.close()
        return None
    return row


def bound_live(row):
    if row is None or not row._release.alive:
        return False
    poller = select.poll()
    poller.register(row.descriptor, select.POLLIN)
    if poller.poll(0):
        return False  # The original process exited, even if its PID was reused.
    current = process_row(row['pid'])
    return (_same_identity(row, current) and current['state'] not in ('Z','X')
            and not poller.poll(0))


def _child_pids(parent):
    # Follow only this parent's kernel child lists, including loader threads.
    children = set()
    for thread in os.listdir('/proc/%d/task' % parent):
        try:
            with open('/proc/%d/task/%s/children' % (parent,thread), encoding='ascii') as stream:
                children.update(int(value) for value in stream.read().split())
        except (FileNotFoundError, ProcessLookupError):
            continue
    return children


class _TreeChanged(Exception):
    pass


def descendants(root, root_identity=None):
    """Return leased descendants after closing every parent ownership branch.

    A pidfd stays open from discovery through traversal and signal use. A
    replaced parent can never lend its numeric PID to an unrelated subtree.
    Bounded retries cover reparenting; persistent churn fails closed.
    """
    owner = root_identity if root_identity is not None else bind_process(root)
    try:
        for attempt in range(4):
            rows, pending = {}, [owner]
            try:
                if not bound_live(owner):
                    return []
                root_children = None
                while pending:
                    parent = pending.pop()
                    if not bound_live(parent):
                        raise _TreeChanged()
                    children = _child_pids(parent['pid'])
                    if parent is owner:
                        root_children = children
                    staged = []
                    for pid in sorted(children):
                        if pid in rows:
                            continue
                        row = bind_process(pid)
                        if row is None:
                            continue
                        rows[pid] = row  # Retain its original pidfd for cleanup.
                        if row['ppid'] != parent['pid']:
                            raise _TreeChanged()
                        if bound_live(row):
                            staged.append(row)
                    if not bound_live(parent):
                        raise _TreeChanged()
                    pending.extend(staged)
                if not bound_live(owner) or _child_pids(root) != root_children or not bound_live(owner):
                    raise _TreeChanged()
                if any(not bound_live(row) and row['state'] not in ('Z','X') for row in rows.values()):
                    raise _TreeChanged()
                return [row for pid,row in sorted(rows.items()) if bound_live(row)]
            except (FileNotFoundError, ProcessLookupError, _TreeChanged):
                for row in rows.values():
                    row.close()
                if not bound_live(owner):
                    return []
        raise RuntimeError('Owned process tree changed during identity-closed inventory')
    finally:
        if root_identity is None and owner is not None:
            owner.close()


def signal_owned(row, sig):
    if not isinstance(row, ProcessIdentity):
        raise TypeError('Signals require the originally owned pidfd lease')
    if not bound_live(row):
        return
    try:
        pidfd_send_signal(row.descriptor, sig)
    except ProcessLookupError:
        pass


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
        if not stopped and worker.returncode == 0 and members:
            # A child can still be exiting after its parent closes the last pipe.
            deadline = time.monotonic() + grace
            while members and not stopped and time.monotonic() < deadline:
                time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
                members = descendants(os.getpid())
        status['members_before_cleanup'] = [row['pid'] for row in members]
        if stopped:
            status.update(error='Worker supervisor interrupted', error_type='SupervisorInterrupted')
        elif members and worker.returncode == 0:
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
