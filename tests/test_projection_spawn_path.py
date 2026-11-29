"""Real spawn bootstrap path regression; host metadata only, no model/device."""
import copy
import multiprocessing
import multiprocessing.spawn as spawn
from pathlib import Path
import shutil
import sys

import pytest

import runtime_context as runtime
import runtime_projection as projection
from _projection_fixture import projection_fixture
from test_runtime_projection import bind


def _child_inventory(connection, generated_site):
    # A real new interpreter must discover original metadata before importing
    # any framework. It deliberately does not create a child fake activation.
    snapshot, errors = runtime.installation_snapshot(('torch',))
    connection.send(dict(sys_path=sys.path, snapshot=snapshot, errors=errors,
                         projected_site_present=generated_site in sys.path,
                         framework_loaded=any(name in sys.modules for name in ('torch', 'jittor'))))
    connection.close()


def test_spawn_payload_omits_only_owned_projection_and_keeps_parent_and_original_roots(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    original = spawn.get_preparation_data
    sibling = tmp_path/'similar-runtime-site-packages'
    sibling.mkdir()
    monkeypatch.syspath_prepend(str(sibling))
    with runtime._installation_guard(item.config, item.record, ('torch',), state := {}):
        bind(item, state)
        before = list(sys.path)
        payload = spawn.get_preparation_data('metadata-path-test')
        assert sys.path == before and str(item.generated) in sys.path
        assert str(item.generated) not in payload['sys_path']
        assert str(item.site) in payload['sys_path'] and str(sibling) in payload['sys_path']
        assert payload['sys_path'] == [path for path in before if path != str(item.generated)]
    assert spawn.get_preparation_data is original
    assert item.record['runtime_spawn_path_isolation']['restored']
    assert runtime.installation_receipt_valid(item.record)


def _real_spawn_before_framework_import_case(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    context = multiprocessing.get_context('spawn')
    receive, send = context.Pipe(duplex=False)
    with runtime._installation_guard(item.config, item.record, ('torch',), state := {}):
        bind(item, state)
        process = context.Process(target=_child_inventory, args=(send, str(item.generated)))
        process.start()
        send.close()
        try:
            assert receive.poll(20), 'Harmless metadata child did not respond'
            result = receive.recv()
            process.join(timeout=10)
            assert process.exitcode == 0
        finally:
            receive.close()
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
        assert result['errors'] == {} and not result['framework_loaded']
        assert not result['projected_site_present']
        assert result['snapshot']['torch']['version'] == '2.7.1'
        roots = [row['installation_root']['resolved_path']
                 for row in result['snapshot']['torch']['distribution_candidates']]
        assert str(item.site) in roots and str(item.generated) not in roots
    assert item.record['installation_identity_verified']
    assert runtime.installation_receipt_valid(item.record)
    return {'metadata_child_pid': process.pid, 'metadata_child_actual_exit': process.exitcode,
            'all_original_case_assertions_reached': True, 'original_child_result': result,
            'installation_receipt_valid_after_original_case': runtime.installation_receipt_valid(item.record)}


def test_real_spawn_before_framework_import_sees_original_torch_metadata(tmp_path, monkeypatch):
    if not sys.platform.startswith('linux'):
        # Preserve the original case on platforms without Linux's /proc child
        # inventory; no Linux-only control helper is imported there.
        _real_spawn_before_framework_import_case(tmp_path, monkeypatch)
        return
    # Spawn's stdlib resource tracker belongs to its interpreter lifetime.
    # Keep the complete real-spawn case in a short-lived interpreter so later
    # conservative observer contracts see the suite's actual clean parent.
    import hashlib
    import json
    import os
    import secrets
    import signal
    import subprocess
    import time

    script = Path(__file__).with_name('_isolated_projection_spawn_case.py').resolve(strict=True)
    receipt = tmp_path / 'actual-isolated-real-spawn-receipt.json'
    nonce = secrets.token_hex(16)
    argv = [sys.executable, '-I', '-B', str(script), str(tmp_path / 'actual-child-case'), str(receipt), nonce]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    process = subprocess.Popen(argv, cwd=Path(__file__).resolve().parents[1], env=env,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True, text=True)
    try:
        stdout, stderr = process.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        # Signal only this fixture's still-owned new session/group.  A cleanup
        # is a failure and never substitutes for the natural0 success below.
        if process.poll() is None:
            assert os.getpgid(process.pid) == os.getsid(process.pid) == process.pid
            assert Path('/proc', str(process.pid)).stat().st_uid == os.getuid()
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate(timeout=10)
        raise
    assert process.returncode == 0, (stdout, stderr)
    value = json.loads(receipt.read_bytes())
    assert value['schema'] == 'isolated-real-spawn-host-fixture-receipt-v1' and value['nonce'] == nonce
    isolated = value['isolated_interpreter']
    assert isolated['pid'] == isolated['pgid'] == isolated['sid'] == process.pid
    assert isolated['ppid'] == os.getpid() and isolated['uid'] == os.getuid()
    raw = Path(__file__).resolve().read_bytes()
    assert value['source'] == {'path': str(Path(__file__).resolve()), 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    observed = value['original_real_spawn_case']
    assert observed['metadata_child_actual_exit'] == 0 and observed['all_original_case_assertions_reached']
    assert observed['installation_receipt_valid_after_original_case']
    assert not value['framework_loaded'] and value['fixture_only_no_model_or_device_qualification']
    tracker = value['read_only_resource_tracker_identity']
    assert tracker['ppid'] == process.pid and tracker['uid'] == os.getuid()
    assert tracker['pgid'] == tracker['sid'] == process.pid
    end = time.monotonic() + 3
    reaped_adopted_tracker = []
    while Path('/proc', str(tracker['pid'])).exists() and time.monotonic() < end:
        target = Path('/proc', str(tracker['pid']))
        try:
            raw_stat = (target / 'stat').read_text()
            row = raw_stat[raw_stat.rfind(')') + 2:].split()
            assert target.stat().st_uid == tracker['uid']
            assert int(row[2]) == tracker['pgid'] and int(row[3]) == tracker['sid']
            assert int(row[19]) == tracker['birth_ticks']
            if row[0] == 'Z' and int(row[1]) == os.getpid():
                pid, status = os.waitpid(tracker['pid'], os.WNOHANG)
                if pid:
                    reaped_adopted_tracker.append({'pid': pid, 'wait_status': status})
                    assert pid == tracker['pid'] and os.waitstatus_to_exitcode(status) == 0
        except (FileNotFoundError, ProcessLookupError):
            break
        time.sleep(.02)
    assert not Path('/proc', str(tracker['pid'])).exists(), value
    (tmp_path / 'actual-outer-spawn-isolation.json').write_text(json.dumps({
        'isolated_argv': argv, 'actual_isolated_exit': process.returncode,
        'isolated_stdout': stdout, 'isolated_stderr': stderr,
        'receipt': value, 'reaped_verified_adopted_tracker': reaped_adopted_tracker,
        'tracker_PID_absent': True, 'forced_cleanup_used': False}, indent=2) + '\n')



def test_unknown_copy_is_retained_and_original_installation_guard_rejects_it(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    original = spawn.get_preparation_data
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state := {}):
            bind(item, state)
            foreign = tmp_path/'unowned/site-packages'
            shutil.copytree(item.directory, foreign/item.directory.name)
            sys.path.insert(0, str(foreign))
            payload = spawn.get_preparation_data('unknown-copy-test')
            assert str(foreign) in payload['sys_path']
            assert str(item.generated) not in payload['sys_path']
    assert spawn.get_preparation_data is original
    assert not item.record['installation_identity_verified']


def test_changed_source_cannot_authorize_spawn_path_filtering(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    original = spawn.get_preparation_data
    with pytest.raises(ValueError, match='Runtime metadata projection'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state := {}):
            bind(item, state)
            path = item.root/'shim/runtime.py'
            path.write_bytes(path.read_bytes()+b'\n# Changed owner code\n')
            spawn.get_preparation_data('changed-source-test')
    assert spawn.get_preparation_data is original
    assert not item.record['installation_identity_verified']


def test_parent_error_and_tampered_ledger_do_not_leak_spawn_patch(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    original = spawn.get_preparation_data
    failure = LookupError('original body failure')
    with pytest.raises(LookupError) as captured:
        with runtime._installation_guard(item.config, item.record, ('torch',), state := {}):
            bind(item, state)
            item.record['runtime_spawn_path_isolation']['parent_pid'] = 0
            raise failure
    assert captured.value is failure and spawn.get_preparation_data is original
    assert not item.record['installation_identity_verified']
    assert any(row['guard'] == 'runtime_spawn_path_isolation' for row in item.record['runtime_guard_errors'])


def test_replaced_spawn_function_is_rejected_and_original_restored(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    original = spawn.get_preparation_data
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state := {}):
            bind(item, state)
            spawn.get_preparation_data = lambda name: {'sys_path': []}
    assert spawn.get_preparation_data is original
    assert not item.record['installation_identity_verified']


@pytest.mark.parametrize('change', ['original-root-drop', 'unbound-site', 'parent', 'closed'])
def test_serialized_isolation_audit_cannot_hide_other_paths(tmp_path, monkeypatch, change):
    item = projection_fixture(tmp_path, monkeypatch)
    with runtime._installation_guard(item.config, item.record, ('torch',), state := {}):
        bind(item, state)
        spawn.get_preparation_data('receipt-test')
    forged = copy.deepcopy(item.record)
    audit = forged['runtime_spawn_path_isolation']
    if change == 'original-root-drop':
        event = audit['events'][0]
        event['child_sys_path'].remove(str(item.site))
    elif change == 'unbound-site':
        audit['site_root']['resolved_path'] = str(item.site)
    elif change == 'parent':
        audit['parent_pid'] += 1
    else:
        audit['restored'] = False
    assert not runtime.installation_receipt_valid(forged)
    assert runtime.installation_receipt_valid(item.record)


def test_no_projection_never_patches_spawn_preparation():
    original = spawn.get_preparation_data
    assert projection.bind_spawn_path_isolation({}, None, ()) is None
    projection.close_spawn_path_isolation({}, None)
    assert spawn.get_preparation_data is original
