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


def test_real_spawn_before_framework_import_sees_original_torch_metadata(tmp_path, monkeypatch):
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
