"""Real file/stdlib I/O contracts; synthetic tensors grant no device support."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

import unit_evidence
from check_unit_evidence import EvidenceAuditError, audit_run
from test_check_unit_evidence import evidence
from test_unit_evidence import fixture_backend, source_fixture


NODE = 'tests/test_observed.py::test_case'


class Stream:
    def __init__(self, stream):
        self.stream = stream
        self.lines = []
        self.failure = None
        self.flushes = self.closes = 0

    def write(self, line):
        if self.failure == 'write':
            raise OSError('write fixture')
        if self.failure == 'short':
            return self.stream.write(line[:5])
        self.lines.append(line)
        return self.stream.write(line)

    def flush(self):
        self.flushes += 1
        if self.failure == 'flush':
            raise OSError('flush fixture')
        return self.stream.flush()

    def close(self):
        self.closes += 1
        self.stream.close()
        if self.failure == 'close':
            raise OSError('close fixture')


def observer(tmp_path, monkeypatch):
    root, _, workload = source_fixture(tmp_path, 'answer = 4\nassert answer == 4')
    trace = tmp_path / 'traces'
    original = Path.open
    opened = []

    def open_trace(path, mode='r', *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        if path.parent == trace and mode == 'x':
            assert kwargs['buffering'] == 64 * 1024
            wrapped = Stream(stream)
            opened.append(wrapped)
            return wrapped
        return stream

    monkeypatch.setattr(Path, 'open', open_trace)
    torch, jt = fixture_backend()
    result = unit_evidence.NodeEvidence(torch, jt, 'cpu', trace, root)
    result.start(NODE)
    return result, opened[0], workload


def test_block_buffer_retains_every_unicode_line_in_exact_write_order(tmp_path, monkeypatch):
    item, stream, workload = observer(tmp_path, monkeypatch)
    assert json.loads(item._trace_path.read_text())['event'] == 'node_start'
    workload()
    for index in range(1000):
        item._write('fixture', index=index, value='完整 JSON 行 ' + 'x' * 140)
    assert stream.flushes == 1
    item.record_lifecycle(NODE, 'setup', 'passed')
    visible = [json.loads(line) for line in item._trace_path.read_text().splitlines()]
    assert visible[-1]['event'] == 'lifecycle'
    assert [row['index'] for row in visible if row['event'] == 'fixture'] == list(range(1000))
    item.record_lifecycle(NODE, 'call', 'passed')
    item.record_lifecycle(NODE, 'teardown', 'passed')
    record = item.finish(NODE)
    payload = Path(record['trace_path']).read_bytes()
    assert payload == ''.join(stream.lines).encode('utf-8')
    assert len(payload.splitlines()) == record['trace_events']
    assert record['trace_sha256'] == hashlib.sha256(payload).hexdigest()
    assert stream.closes == 1


def test_concurrent_writes_remain_complete_and_in_stream_order(tmp_path, monkeypatch):
    item, stream, _ = observer(tmp_path, monkeypatch)
    barrier = threading.Barrier(4)

    def writer(number):
        barrier.wait()
        for index in range(75):
            item._write('fixture', writer=number, index=index)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    record = item.finish(NODE)
    payload = Path(record['trace_path']).read_bytes()
    assert payload == ''.join(stream.lines).encode()
    rows = [json.loads(line) for line in payload.splitlines()]
    events = [row for row in rows if row['event'] == 'fixture']
    assert len(events) == 300
    for number in range(4):
        assert [row['index'] for row in events if row['writer'] == number] == list(range(75))
    assert record['worker_scope'] == 'unobserved_workers'
    assert not record['device_pass_eligible']


@pytest.mark.parametrize('failure', ['write', 'short', 'flush'])
def test_write_or_lifecycle_flush_failure_is_latched_and_closes(tmp_path, monkeypatch, failure):
    item, stream, _ = observer(tmp_path, monkeypatch)
    stream.failure = failure
    with pytest.raises(OSError):
        item.record_lifecycle(NODE, 'call', 'passed')
    stream.failure = None
    with pytest.raises(RuntimeError, match='previously failed'):
        item.finish(NODE)
    assert stream.stream.closed and stream.closes == 1
    assert item._node is None and item.placements == {}


@pytest.mark.parametrize('failure', ['flush', 'close'])
def test_finish_flush_or_close_failure_never_publishes_receipt(tmp_path, monkeypatch, failure):
    item, stream, _ = observer(tmp_path, monkeypatch)
    stream.failure = failure
    with pytest.raises(OSError, match=failure):
        item.finish(NODE)
    assert stream.stream.closed and stream.closes == 1
    assert item._node is None and item.placements == {}


def test_finish_exception_flushes_existing_rows_and_closes_without_receipt(tmp_path, monkeypatch):
    item, stream, _ = observer(tmp_path, monkeypatch)
    item._write('fixture', value='buffered before error')
    with pytest.raises(ValueError, match='Invalid pytest lifecycle'):
        item.finish(NODE, [{'when': 'invalid', 'outcome': 'passed'}])
    assert stream.stream.closed and item.placements == {} and item._node is None
    assert b'buffered before error' in item._trace_path.read_bytes()


def test_start_flush_failure_closes_and_leaves_no_active_observer(tmp_path, monkeypatch):
    root, _, _ = source_fixture(tmp_path, 'pass')
    original = Path.open
    opened = []

    def failed(path, mode='r', *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        if mode == 'x':
            stream = Stream(stream)
            stream.failure = 'flush'
            opened.append(stream)
        return stream

    monkeypatch.setattr(Path, 'open', failed)
    torch, jt = fixture_backend()
    item = unit_evidence.NodeEvidence(torch, jt, 'cpu', tmp_path/'trace', root)
    with pytest.raises(OSError, match='flush'):
        item.start(NODE)
    assert opened[0].stream.closed
    assert item._node is None and item.placements == {} and item not in unit_evidence._ACTIVE


def test_forced_process_death_keeps_partial_trace_and_cannot_pass_audit(tmp_path):
    # Build an otherwise valid host fixture, then replace its trace with an
    # actually interrupted observer's trace. No device/framework is imported.
    run, expected, _ = evidence(tmp_path/'complete', backend='torch')
    script = tmp_path/'worker.py'
    trace = tmp_path/'interrupted'
    ready = tmp_path/'ready'
    script.write_text('''from pathlib import Path
import time
from test_unit_evidence import fixture_backend, source_fixture
from unit_evidence import NodeEvidence
root, _, _ = source_fixture(Path(__file__).parent/'child', 'pass')
torch,jt = fixture_backend()
item = NodeEvidence(torch,jt,'cpu',Path(__file__).parent/'interrupted',root)
item.start('tests/test_observed.py::test_case')
item.record_lifecycle('tests/test_observed.py::test_case','setup','passed')
Path(__file__).with_name('ready').write_text('ready')
time.sleep(60)
''', encoding='utf-8')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(unit_evidence.ROOT/'tools'), str(unit_evidence.ROOT/'tests'), os.environ.get('PYTHONPATH','')]), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    child = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 15
        while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert ready.exists(), child.communicate(timeout=1)
        child.kill()
        child.communicate(timeout=10)
        assert child.returncode != 0
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=10)
    path = next(trace.glob('*.jsonl'))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]['event'] == 'node_start' and rows[-1]['event'] == 'lifecycle'
    assert not any(row['event'] == 'node_finish' for row in rows)
    placement = run['node_placement'][NODE]
    placement.update(trace_path=str(path), trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), trace_events=len(rows))
    with pytest.raises(EvidenceAuditError):
        audit_run(run, expected)
