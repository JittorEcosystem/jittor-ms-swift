"""Original diagnostics must survive temporary-directory cleanup and raw audit."""
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

import generated_outputs as outputs


NODES = ['tests/general/test_arch.py']


def retain(tmp_path, payload=b'{"msg":"error","model":"original/model"}\n'):
    work, destination = tmp_path / 'work', tmp_path / 'retained'
    work.mkdir()
    (work / 'model_arch.jsonl').write_bytes(payload)
    value = outputs.capture(work, destination, NODES)
    return work, destination, {'selected_nodes': NODES, 'generated_outputs': value}


def test_original_bytes_survive_work_directory_removal(tmp_path):
    work, destination, record = retain(tmp_path)
    original = (work / 'model_arch.jsonl').read_bytes()
    (work / 'model_arch.jsonl').unlink()
    work.rmdir()
    assert (destination / 'model_arch.jsonl').read_bytes() == original
    assert outputs.verify_record(record)['files']['model_arch.jsonl']['sha256'] == hashlib.sha256(original).hexdigest()
    assert 'does not establish' in record['generated_outputs']['scope']


def test_missing_diagnostic_is_explicit_not_created(tmp_path):
    work = tmp_path / 'work'
    work.mkdir()
    value = outputs.capture(work, tmp_path / 'retained', NODES)
    assert value['files'] == {'model_arch.jsonl': {'status': 'absent'}}
    assert outputs.verify_record({'selected_nodes': NODES, 'generated_outputs': value}) == value


def test_unreviewed_file_creates_no_output_directory(tmp_path):
    assert outputs.capture(tmp_path, tmp_path / 'unused', ['tests/general/test_stream.py']) is None
    assert not (tmp_path / 'unused').exists()
    assert outputs.verify_record({'selected_nodes': ['tests/general/test_stream.py']}) is None


@pytest.mark.parametrize('payload', [b'', b'\x00\xff\n', b'a' * (1024 * 1024 + 17)],
                         ids=['empty', 'binary', 'over-one-chunk'])
def test_binary_empty_and_large_originals_preserved(tmp_path, payload):
    _, destination, record = retain(tmp_path, payload)
    assert (destination / 'model_arch.jsonl').read_bytes() == payload
    assert outputs.verify_record(record)['files']['model_arch.jsonl']['bytes'] == len(payload)


@pytest.mark.parametrize('change', ['missing', 'mutated', 'false_verified', 'wrong_observer', 'missing_receipt', 'extra_file'])
def test_raw_audit_rejects_lost_or_forged_diagnostic(tmp_path, change):
    _, destination, record = retain(tmp_path)
    if change == 'missing':
        (destination / 'model_arch.jsonl').unlink()
    elif change == 'mutated':
        (destination / 'model_arch.jsonl').write_bytes(b'changed')
    elif change == 'false_verified':
        record['generated_outputs']['verified'] = False
    elif change == 'wrong_observer':
        record['generated_outputs']['observer_sha256'] = '0' * 64
    elif change == 'missing_receipt':
        del record['generated_outputs']
    else:
        record['generated_outputs']['files']['unreviewed.txt'] = {'status': 'absent'}
    with pytest.raises(ValueError):
        outputs.verify_record(record)


def test_existing_output_directory_never_overwritten(tmp_path):
    work, destination, record = retain(tmp_path)
    original = copy.deepcopy(record)
    with pytest.raises(FileExistsError):
        outputs.capture(work, destination, NODES)
    assert outputs.verify_record(record) == original['generated_outputs']


def test_source_directory_rejected(tmp_path):
    (tmp_path / 'model_arch.jsonl').mkdir()
    with pytest.raises(ValueError, match='regular file'):
        outputs.capture(tmp_path, tmp_path / 'retained', NODES)


@pytest.mark.skipif(os.name == 'nt', reason='Windows symlink creation requires an external privilege')
@pytest.mark.parametrize('retained', [False, True])
def test_source_and_retained_symlinks_rejected(tmp_path, retained):
    if retained:
        _, destination, record = retain(tmp_path)
        path = destination / 'model_arch.jsonl'
        payload = tmp_path / 'payload'
        payload.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(payload)
        with pytest.raises(ValueError):
            outputs.verify_record(record)
    else:
        (tmp_path / 'payload').write_bytes(b'original')
        (tmp_path / 'model_arch.jsonl').symlink_to(tmp_path / 'payload')
        with pytest.raises(ValueError, match='regular file'):
            outputs.capture(tmp_path, tmp_path / 'retained', NODES)


def test_source_replaced_between_stat_and_open_rejected(tmp_path, monkeypatch):
    path = tmp_path / 'model_arch.jsonl'
    path.write_bytes(b'original')
    original_open = outputs.os.open

    def replace_then_open(source, flags):
        path.rename(tmp_path / 'original')
        path.write_bytes(b'replacement')
        return original_open(source, flags)

    monkeypatch.setattr(outputs.os, 'open', replace_then_open)
    with pytest.raises(ValueError, match='changed before retention'):
        outputs.capture(tmp_path, tmp_path / 'retained', NODES)


@pytest.mark.parametrize('failure,expected_code', [('exit', 1), ('timeout', 124), ('launch', 1)])
def test_launcher_retains_original_diagnostic_on_failure_before_cleanup(tmp_path, monkeypatch, failure, expected_code):
    import run_upstream_tests as runner

    output = tmp_path / 'external' / 'run.json'
    payload = b'{"msg":"error","model_type":"original"}\n'
    work_directories = []

    def failed_worker(command, **kwargs):
        work = Path(kwargs['cwd'])
        work_directories.append(work)
        (work / 'model_arch.jsonl').write_bytes(payload)
        if failure == 'timeout':
            raise runner.subprocess.TimeoutExpired(command, kwargs['timeout'])
        if failure == 'launch':
            raise OSError('host fixture launch failure')
        return {'returncode': 1, 'worker_process_exit_code': 1, 'error': None,
                'error_type': None, 'process_control': {'closed': True}}

    monkeypatch.setattr(runner, 'run_worker', failed_worker)
    monkeypatch.setattr(runner.sys, 'argv', ['runner', '--backend', 'torch', '--device', 'cpu',
                                          '--node', NODES[0], '--output', str(output)])
    assert runner.main() == expected_code
    assert work_directories and not work_directories[0].exists()
    record = json.loads(output.read_bytes())
    value = outputs.verify_record(record)
    assert (Path(value['directory']) / 'model_arch.jsonl').read_bytes() == payload
    assert record['exit_code'] == expected_code and record['missing_worker_receipt'] is True
