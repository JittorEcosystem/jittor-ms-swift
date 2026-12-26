"""Short-lived real-spawn host fixture; no framework or device qualification."""
from hashlib import sha256
import json
import multiprocessing.resource_tracker
import os
from pathlib import Path
import sys


def identity(pid):
    root = Path('/proc') / str(pid)
    text = (root / 'stat').read_text()
    row = text[text.rfind(')') + 2:].split()
    return {'pid': pid, 'uid': root.stat().st_uid, 'ppid': int(row[1]),
            'pgid': int(row[2]), 'sid': int(row[3]), 'birth_ticks': int(row[19]),
            'actual_cmdline': (root / 'cmdline').read_bytes().decode(errors='replace')}


def main(case_root, receipt_path, nonce):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / 'tests'), str(root / 'tools/training'), str(root / 'tools'), str(root)]
    import pytest
    import test_projection_spawn_path as original
    case = Path(case_root)
    case.mkdir()
    # The existing real-spawn case runs unchanged through its last assertion.
    # Only a returned metadata observation follows those original statements.
    with pytest.MonkeyPatch.context() as monkeypatch:
        observation = original._real_spawn_before_framework_import_case(case, monkeypatch)
    tracker_pid = multiprocessing.resource_tracker._resource_tracker._pid
    assert tracker_pid is not None
    source = Path(original.__file__).resolve(strict=True)
    raw = source.read_bytes()
    record = {'schema': 'isolated-real-spawn-host-fixture-receipt-v1', 'nonce': nonce,
              'isolated_interpreter': identity(os.getpid()),
              'source': {'path': str(source), 'sha256': sha256(raw).hexdigest(), 'bytes': len(raw)},
              'original_real_spawn_case': observation,
              'read_only_resource_tracker_identity': identity(tracker_pid),
              'framework_loaded': any(name in sys.modules for name in ('torch', 'jittor', 'swift', 'transformers')),
              'fixture_only_no_model_or_device_qualification': True}
    assert not record['framework_loaded']
    with Path(receipt_path).open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    # Do not call resource_tracker._stop or alter its globals.  Natural exit
    # closes this interpreter's real tracker pipe; stdlib EOF shuts it down.


if __name__ == '__main__':
    assert len(sys.argv) == 4
    main(*sys.argv[1:])
