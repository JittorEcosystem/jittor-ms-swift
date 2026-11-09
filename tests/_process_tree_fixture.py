"""Host-only real process tree; no framework, model, network, or device imports."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def identity():
    row = {'pid':os.getpid(), 'ppid':os.getppid()}
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] * 5
        values = [ctypes.c_ulonglong() for _ in range(4)]
        if not kernel.GetProcessTimes(kernel.GetCurrentProcess(), *[ctypes.byref(v) for v in values]):
            raise ctypes.WinError(ctypes.get_last_error())
        row['creation_filetime'] = values[0].value
    else:
        row.update(pgid=os.getpgrp(), sid=os.getsid(0))
        payload = Path('/proc/%d/stat' % os.getpid()).read_text()
        row['start_ticks'] = int(payload[payload.rfind(')')+2:].split()[19])
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=('root','child','grandchild'), required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--mode', choices=('hang','leave','crash'), default='hang')
    parser.add_argument('--ignore-term', action='store_true')
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--installation-receipt', type=Path)
    parser.add_argument('--detached', action='store_true')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.ignore_term and os.name != 'nt':
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if args.role != 'grandchild':
        child = 'child' if args.role == 'root' else 'grandchild'
        command = [sys.executable, str(Path(__file__).resolve()), '--role', child,
                   '--directory', str(args.directory)]
        if args.ignore_term:
            command.append('--ignore-term')
        if args.detached:
            command.append('--detached')
        subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                         start_new_session=args.detached and os.name != 'nt')
    marker = args.directory/(args.role+'.json')
    pending = marker.with_suffix('.pending')
    pending.write_text(json.dumps(identity()), encoding='utf-8')
    pending.replace(marker)
    if args.role == 'root':
        deadline = time.monotonic() + 15
        while not (args.directory/'grandchild.json').is_file():
            if time.monotonic() >= deadline:
                raise RuntimeError('Grandchild did not start')
            time.sleep(0.01)
        if args.receipt:
            receipt = json.loads(args.installation_receipt.read_bytes()) if args.installation_receipt else {}
            receipt.update(kind='host-launcher-fixture',exit_code=0,numerical_support=False)
            with args.receipt.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(json.dumps(receipt)+'\n')
        if args.mode == 'leave':
            return 0
        if args.mode == 'crash':
            os._exit(7)
    while True:
        time.sleep(0.05)


if __name__ == '__main__':
    raise SystemExit(main())
