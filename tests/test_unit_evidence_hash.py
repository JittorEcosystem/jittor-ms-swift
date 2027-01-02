"""Real bounded file hashing; these host contracts import no framework."""
import hashlib
import json
from pathlib import Path

import pytest

import unit_evidence
from test_unit_evidence_buffer import NODE, observer


CHUNK = 1024 * 1024


class BoundedReader:
    def __init__(self, stream, reads, fail_after=None):
        self.stream, self.reads, self.fail_after = stream, reads, fail_after

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()

    def read(self, size=-1):
        assert 0 < size <= CHUNK, 'Hashing must use a bounded positive read'
        if self.fail_after is not None and len(self.reads) == self.fail_after:
            raise OSError('trace hash read fixture')
        value = self.stream.read(size)
        self.reads.append((size, len(value)))
        return value


def bounded_hash_io(monkeypatch, path, fail_after=None):
    original_open = Path.open
    reads, opened = [], []

    def open_file(current, mode='r', *args, **kwargs):
        stream = original_open(current, mode, *args, **kwargs)
        if current == path and mode == 'rb':
            wrapped = BoundedReader(stream, reads, fail_after)
            opened.append(wrapped)
            return wrapped
        return stream

    def forbidden_read_bytes(current):
        raise AssertionError('Hashing must not materialize a whole file')

    monkeypatch.setattr(Path, 'open', open_file)
    monkeypatch.setattr(Path, 'read_bytes', forbidden_read_bytes)
    return reads, opened


@pytest.mark.parametrize('size', [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK + 137])
def test_sha_matches_complete_real_file_with_bounded_reads(tmp_path, monkeypatch, size):
    path = tmp_path / 'complete.bin'
    pattern = bytes(range(256)) * 4096
    expected = hashlib.sha256()
    remaining = size
    with path.open('wb') as stream:
        while remaining:
            block = pattern[:min(remaining, len(pattern))]
            stream.write(block)
            expected.update(block)
            remaining -= len(block)
    reads, opened = bounded_hash_io(monkeypatch, path)
    assert unit_evidence._sha(path) == expected.hexdigest()
    assert sum(actual for requested, actual in reads) == size
    assert reads[-1] == (CHUNK, 0)
    assert all(requested == CHUNK for requested, actual in reads)
    assert len(opened) == 1 and opened[0].stream.closed


def test_finish_closes_complete_trace_before_hash_then_publishes(tmp_path, monkeypatch):
    item, stream, _ = observer(tmp_path, monkeypatch)
    for phase in ('setup', 'call', 'teardown'):
        item.record_lifecycle(NODE, phase, 'passed')
    original_sha = unit_evidence._sha
    checked = []

    def verify_order(path):
        if Path(path) == item._trace_path:
            assert stream.stream.closed
            assert item._node is None and NODE not in item.placements
            with Path(path).open(encoding='utf-8') as source:
                rows = [json.loads(line) for line in source]
            assert rows[-1]['event'] == 'node_finish'
            assert rows[-1]['placement']['lifecycle_complete']
            checked.append(path)
        return original_sha(path)

    monkeypatch.setattr(unit_evidence, '_sha', verify_order)
    record = item.finish(NODE)
    assert checked == [item._trace_path]
    assert item.placements[NODE] is record
    assert record['trace_sha256'] == original_sha(item._trace_path)
    assert record['trace_events'] == len(stream.lines)


def test_hash_read_failure_closes_file_and_never_publishes(tmp_path, monkeypatch):
    item, stream, _ = observer(tmp_path, monkeypatch)
    # Cross the actual hash chunk boundary before injecting the second-read error.
    for index in range(80):
        item._write('fixture', index=index, value='complete Unicode row 完整 ' + 'x' * 20000)
    for phase in ('setup', 'call', 'teardown'):
        item.record_lifecycle(NODE, phase, 'passed')
    reads, opened = bounded_hash_io(monkeypatch, item._trace_path, fail_after=1)
    with pytest.raises(OSError, match='trace hash read fixture'):
        item.finish(NODE)
    assert stream.stream.closed and stream.closes == 1
    assert item._node is None and item.placements == {}
    assert len(reads) == 1 and reads[0] == (CHUNK, CHUNK)
    assert len(opened) == 1 and opened[0].stream.closed
    assert json.loads(stream.lines[-1])['event'] == 'node_finish'
