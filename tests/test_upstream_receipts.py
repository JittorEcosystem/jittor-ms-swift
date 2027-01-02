"""Real temporary files and synthetic process results only, never a device receipt."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import pytest

from _installation_receipts import host_installation_receipt
import check_unit_evidence as audit
import run_upstream_tests as runner


NODE = 'tests/utils/test_teacher_advantage.py'


def launch(tmp_path, monkeypatch, write_child, *, process_exit=0, control=None, options=()):
    output = tmp_path / 'parent.json'
    seen = {}
    monkeypatch.setattr(sys, 'argv', ['runner', '--backend', 'torch', '--device', 'cpu',
                                      '--node', NODE, '--output', str(output), *options])

    def run(command, **kw):
        args = inspect.signature(runner.execute).bind(*json.loads(command[-1]))
        args.apply_defaults()
        seen.update(args=args.arguments, cwd=str(kw['cwd']), env=kw['env'])
        child = Path(args.arguments['evidence'])
        write_child(child)
        return dict(returncode=process_exit, worker_process_exit_code=process_exit,
                    process_control=control if control is not None else {'closed': True},
                    error=None, error_type=None)

    monkeypatch.setattr(runner, 'run_worker', run)
    code = runner.main()
    record = json.loads(output.read_bytes())
    assert code == record['exit_code']
    return record, seen


def passing_fixture(tmp_path):
    return dict(host_installation_receipt(tmp_path), kind='official-tests', exit_code=0)


@pytest.mark.parametrize('mutation', [None, 'partial', 'missing', 'modified', 'multiple', 'unrequested'])
def test_interactive_input_is_bound_to_launcher_and_one_test(tmp_path, monkeypatch, mutation):
    transcript = tmp_path / 'stdin.txt'
    transcript.write_bytes(b'hello\nexit\n')
    identity, _ = runner.interactive_input(transcript)
    options = () if mutation == 'unrequested' else ('--stdin-file', str(transcript))

    def write(path):
        child = passing_fixture(tmp_path)
        child['collected'] = [NODE + '::test_case']
        if mutation == 'multiple':
            child['collected'].append(NODE + '::test_extra')
        if mutation == 'modified':
            transcript.write_bytes(b'other\nexit\n')
        if mutation != 'missing':
            child['interactive_input'] = dict(before=identity, after=identity, fully_read=mutation != 'partial')
        path.write_text(json.dumps(child), encoding='utf-8')

    record, seen = launch(tmp_path, monkeypatch, write, options=options)
    if mutation is None:
        assert record['exit_code'] == 0
        assert seen['args']['stdin_input'] == identity
        assert not seen['args']['lifecycle_only']
    else:
        assert record['exit_code'] != 0
        assert 'interactive input' in record['worker_receipt_error'].lower()


@pytest.mark.parametrize('extra', [('--collect-only',), ('--node', NODE)])
def test_interactive_input_rejects_collection_and_repeated_selection(tmp_path, monkeypatch, extra):
    with pytest.raises(SystemExit) as failure:
        launch(tmp_path, monkeypatch, lambda _: pytest.fail('must not launch'),
               options=('--stdin-file', str(tmp_path / 'stdin.txt'), *extra))
    assert failure.value.code == 2


def test_interactive_selection_rejects_multiple_items_before_execution(tmp_path):
    transcript = tmp_path / 'stdin.txt'
    transcript.write_bytes(b'hello\n')
    identity, _ = runner.interactive_input(transcript)
    marker = tmp_path / 'executed'
    source = tmp_path / 'test_multi_input.py'
    source.write_text(f'from pathlib import Path\ndef test_one(): Path({str(marker)!r}).touch()\n'
                      'def test_two(): pass\n', encoding='utf-8')
    original = sys.stdin
    record = {}
    status = runner.run_interactive_pytest(pytest, ['-q', '-p', 'no:cacheprovider', str(source)],
                                           object(), identity, record)
    assert status == pytest.ExitCode.USAGE_ERROR
    assert not marker.exists() and sys.stdin is original
    assert record['interactive_input']['fully_read'] is False


def test_interactive_input_rejects_changed_bytes_and_restores_stdin(tmp_path, monkeypatch):
    transcript = tmp_path / 'stdin.txt'
    transcript.write_bytes(b'hello\n')
    identity, _ = runner.interactive_input(transcript)
    original = sys.stdin

    def body(*args, **kwargs):
        assert input() == 'hello'
        transcript.write_bytes(b'other\n')
        return 0

    monkeypatch.setattr(pytest, 'main', body)
    with pytest.raises(ValueError, match='changed during execution'):
        runner.run_interactive_pytest(pytest, [], object(), identity, {})
    assert sys.stdin is original
    with pytest.raises(ValueError, match='changed before execution'):
        runner.run_interactive_pytest(pytest, [], object(), identity, {})
    assert sys.stdin is original
    with pytest.raises(ValueError, match='external regular file'):
        runner.interactive_input(runner.ROOT / 'compatibility.json')
    transcript.write_bytes(bytes([255]))
    with pytest.raises(UnicodeDecodeError):
        runner.interactive_input(transcript)


def test_spawn_uses_checkout_tools_and_preserves_inherited_paths(tmp_path, monkeypatch):
    extra = [str(tmp_path / 'a'), str(tmp_path / 'b')]
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(extra))
    record, seen = launch(tmp_path, monkeypatch, lambda path: path.write_text(json.dumps(passing_fixture(tmp_path))),
                          options=('--lifecycle-trace', '--seed', '19'))
    assert record['exit_code'] == 0
    assert seen['args']['lifecycle_only'] and not seen['args']['test_frames_only']
    assert seen['args']['seed'] == 19 and seen['env']['PYTHONHASHSEED'] == '19'
    assert seen['env']['PYTHONPATH'].split(os.pathsep) == [str(runner.ROOT / 'tools'), *extra, seen['cwd']]
    assert not Path(seen['cwd']).exists()


@pytest.mark.parametrize('field', ['launcher_exit_code', 'worker_receipt', 'launcher_error_type', 'process_control'])
def test_child_cannot_supply_parent_only_fields(tmp_path, monkeypatch, field):
    def write(path):
        path.write_text(json.dumps(dict(passing_fixture(tmp_path), **{field: 'foreign'})))

    record, _ = launch(tmp_path, monkeypatch, write)
    assert record['exit_code'] != 0
    assert record['worker_receipt_error']
    assert record['process_control'] == {'closed': True}


@pytest.mark.parametrize('payload', [b'{', b'null', b'{"exit_code": false}', b'{"exit_code": 0, "exit_code": 1}',
                                     b'{"exit_code": 0, "number": NaN}', b'\xff'])
def test_corrupt_worker_bytes_remain_bound_to_a_failed_receipt(tmp_path, monkeypatch, payload):
    record, _ = launch(tmp_path, monkeypatch, lambda path: path.write_bytes(payload))
    assert record['exit_code'] != 0 and record['worker_receipt_error']
    assert record['worker_receipt']['sha256'] == hashlib.sha256(payload).hexdigest()
    assert Path(record['worker_receipt']['path']).read_bytes() == payload


@pytest.mark.parametrize('control', [{'closed': False}, {'closed': True, 'remaining_pids': [123]},
                                     {'closed': True, 'cleanup_errors': ['incomplete']}])
def test_incomplete_process_scope_cannot_succeed(tmp_path, monkeypatch, control):
    record, _ = launch(tmp_path, monkeypatch,
                       lambda path: path.write_text(json.dumps(passing_fixture(tmp_path))), control=control)
    assert record['worker_reported_exit_code'] == 0
    assert record['exit_code'] == record['launcher_exit_code'] != 0
    assert record['process_control'] == control


def test_old_direct_and_old_parent_receipts_remain_distinct(tmp_path):
    child = {'exit_code': 0, 'reports': [], 'selected_nodes': [NODE]}
    assert audit._launcher(child)['verified'] is False
    raw = json.dumps(child, indent=2).encode()
    source = tmp_path / 'worker.json'
    source.write_bytes(raw)
    parent = dict(child, exit_code=124, launcher_exit_code=124, worker_reported_exit_code=0,
                  worker_receipt={'path': str(source), 'sha256': hashlib.sha256(raw).hexdigest()})
    assert audit._launcher(parent)['verified'] is True
    source.write_bytes(raw + b' ')
    with pytest.raises(ValueError, match='SHA256'):
        audit._launcher(parent)


def test_worker_receipt_cannot_be_a_symlink(tmp_path, monkeypatch):
    source = tmp_path / 'elsewhere.json'
    source.write_text(json.dumps(passing_fixture(tmp_path)))

    def write(path):
        try:
            path.symlink_to(source)
        except OSError:
            pytest.skip('symlinks unavailable')

    record, _ = launch(tmp_path, monkeypatch, write)
    assert record['exit_code'] != 0 and record['worker_receipt_error']
    assert source.is_file()


def test_process_crash_remains_primary_when_output_retention_also_fails(tmp_path, monkeypatch):
    def failed(*args):
        raise OSError('capture broke')

    monkeypatch.setattr(runner.generated_outputs, 'capture', failed)
    record, _ = launch(tmp_path, monkeypatch, lambda path: path.write_text('{"exit_code": 7}'), process_exit=-11)
    assert record['exit_code'] == record['launcher_exit_code'] == -11
    assert record['worker_reported_exit_code'] == 7
    assert record['worker_process_exit_code'] == -11
    assert 'capture broke' in record['launcher_error']


def test_retention_failure_does_not_change_a_launch_timeout(tmp_path, monkeypatch):
    def timed_out(*_):
        raise runner.subprocess.TimeoutExpired('host-fixture', 1)

    def failed(*_):
        raise OSError('retention unavailable')

    monkeypatch.setattr(runner.generated_outputs, 'capture', failed)
    record, _ = launch(tmp_path, monkeypatch, timed_out)
    assert record['launcher_exit_code'] == record['exit_code'] == 124
    assert record['launcher_error_type'] == 'TimeoutExpired'
    assert record['launcher_retention_error']['error'] == 'retention unavailable'


def test_audit_checks_ownership_even_when_both_exit_codes_are_zero(tmp_path):
    path = tmp_path / 'worker'
    raw = b'{"exit_code": 0}'
    path.write_bytes(raw)
    record = dict(exit_code=0, launcher_exit_code=0, worker_reported_exit_code=0, worker_process_exit_code=0,
                  worker_receipt={'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()},
                  process_control={'closed': True, 'remaining_pids': []})
    assert audit._launcher(record)['verified']
    record['process_control']['remaining_pids'] = [10]
    with pytest.raises(ValueError, match='process closure'):
        audit._launcher(record)


def test_worker_restores_directory_and_offline_flags_when_body_raises(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import runtime_context

    original = Path.cwd()
    target = tmp_path / 'child.json'
    monkeypatch.setenv('HF_HUB_OFFLINE', 'prior')
    monkeypatch.delenv('MODELSCOPE_OFFLINE', raising=False)
    changes = []

    @contextmanager
    def runtime(*args):
        framework = SimpleNamespace(
            Tensor=type('Tensor', (), {}), get_default_device=lambda: 'prior-device',
            set_default_device=changes.append)
        yield framework, None, {}

    def body(*args, **kwargs):
        assert os.environ['HF_HUB_OFFLINE'] == os.environ['MODELSCOPE_OFFLINE'] == '1'
        os.chdir(tmp_path)
        raise LookupError('primary exception')

    monkeypatch.setattr(runtime_context, 'runtime', runtime)
    monkeypatch.setattr(pytest, 'main', body)
    monkeypatch.setattr(runner, 'check', lambda: {'commit': 'a' * 40, 'version': '4.5.2'})
    try:
        with pytest.raises(LookupError, match='primary exception'):
            runner.execute('torch', 'cpu', target, [NODE], default_device=True)
        assert Path.cwd() == original
        assert changes == ['cpu', 'prior-device']
        assert os.environ['HF_HUB_OFFLINE'] == 'prior'
        assert 'MODELSCOPE_OFFLINE' not in os.environ
        receipt = json.loads(target.read_bytes())
        assert receipt['working_directory_errors']
        assert receipt['error_type'] == 'LookupError'
        assert receipt['exit_code'] == 1
    finally:
        os.chdir(original)
