"""Synthetic host contracts for reopening raw traces; no NPU support is granted."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

from check_unit_evidence import EvidenceAuditError, audit_run, main
from test_unit_evidence import observe


NODE = 'tests/test_observed.py::test_case'
SOURCE = NODE.split('::')[0]


def evidence(tmp_path, backend='jittor', body=None, closed=False, test_frames_only=False, lifecycle_only=False):
    if body is None:
        body = "host = FixtureTensor()\ndevice = FixtureTensor('npu:0', 'device', 'acl')\nassert host is not device"
    placement, _, source = observe(tmp_path, body, platform='ascend', candidate=backend == 'jittor',
                                  test_frames_only=test_frames_only, lifecycle_only=lifecycle_only)
    run = {'kind':'official-tests', 'backend':backend, 'device':'ascend', 'pid':placement['pid'],
           'upstream_commit':'a'*40, 'exit_code':0, 'collected':[NODE], 'collection_errors':[],
           'reports':[{'nodeid':NODE, **phase} for phase in placement['lifecycle']],
           'node_placement':{NODE:placement}}
    if backend == 'jittor':
        run.update(fallback_before=0, fallback_after=0)
    if test_frames_only:
        run['tensor_trace_scope'] = 'test_frames'
    if lifecycle_only:
        run['tensor_trace_scope'] = 'lifecycle'
    expected = {SOURCE:hashlib.sha256(source.read_bytes()).hexdigest()}
    if closed:
        close_launcher(run, tmp_path/'worker.json')
    return run, expected, source


def close_launcher(run, path):
    # A real worker publishes its file before the parent appends its own observations.
    parent_fields = {'worker_reported_exit_code', 'worker_process_exit_code', 'worker_receipt',
                     'process_control', 'generated_outputs', 'test_materialization',
                     'audited_working_directory', 'worker_receipt_error', 'missing_worker_receipt'}
    child = {key: value for key, value in run.items()
             if not key.startswith('launcher_') and key not in parent_fields}
    payload = (json.dumps(child, indent=2) + '\n').encode('utf-8')
    path.write_bytes(payload)
    run.update(launcher_exit_code=0, worker_reported_exit_code=child['exit_code'],
               worker_receipt={'path':str(path),'sha256':hashlib.sha256(payload).hexdigest()})


def rows(run):
    path = Path(run['node_placement'][NODE]['trace_path'])
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def replace_rows(run, changed, *, update_embedded=False):
    placement = run['node_placement'][NODE]
    if update_embedded and changed[-1]['event'] == 'node_finish':
        changed[-1]['placement'] = {key:value for key, value in placement.items()
                                    if key not in ('trace_sha256', 'trace_events')}
    payload = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in changed).encode('utf-8')
    Path(placement['trace_path']).write_bytes(payload)
    placement['trace_sha256'] = hashlib.sha256(payload).hexdigest()
    placement['trace_events'] = len(changed)


@pytest.mark.parametrize('backend', ['jittor', 'torch'])
def test_reopens_candidate_and_oracle_traces_and_closes_launcher(tmp_path, backend):
    run, expected, source = evidence(tmp_path, backend, closed=True)
    # A runner's test-only temporary checkout has already been discarded.
    source.unlink()
    result = audit_run(run, expected)
    node = result['nodes'][NODE]
    assert result['audit_status'] == 'integrity_verified'
    assert result['launch_closure']['verified'] is True
    assert node['trace_integrity_verified'] and node['placement_eligible']
    assert node['eligible_for_device_claim'] is True
    assert result['device_eligible_node_count'] == 1
    assert result['device_support_granted'] is False


def test_direct_legacy_record_has_no_current_ascend_launch_qualification(tmp_path):
    run, expected, _ = evidence(tmp_path)
    result = audit_run(run, expected)
    assert result['nodes'][NODE]['node_device_pass_eligible'] is True
    assert result['launch_closure']['verified'] is False
    assert result['nodes'][NODE]['eligible_for_device_claim'] is False
    assert result['device_eligible_node_count'] == 0


def test_audit_reopens_interactive_input(tmp_path):
    from run_upstream_tests import interactive_input, run_interactive_pytest

    transcript = tmp_path/'input.txt'
    transcript.write_bytes('你好\nexit\n'.encode())
    identity, text = interactive_input(transcript)
    assert text == '你好\nexit\n'
    source = tmp_path/'test_interactive.py'
    source.write_text('def test_interactive():\n    assert input() == "你好"\n    assert input() == "exit"\n',
                      encoding='utf-8')
    original_stdin = sys.stdin
    run, expected, _ = evidence(tmp_path)
    assert run_interactive_pytest(pytest, ['-q', str(source)], object(), identity, run) == 0
    assert sys.stdin is original_stdin and run['interactive_input']['fully_read']
    close_launcher(run, tmp_path/'worker.json')
    assert audit_run(run, expected)['interactive_input'] == run['interactive_input']

    run['interactive_input']['fully_read'] = False
    with pytest.raises(EvidenceAuditError, match='did not consume'):
        audit_run(run, expected)
    run['interactive_input']['fully_read'] = True
    transcript.write_bytes(b'retry\nexit\n')
    with pytest.raises(EvidenceAuditError, match='Persisted interactive input differs'):
        audit_run(run, expected)


def test_test_frame_scope_closes_execution_without_device_qualification(tmp_path):
    run, expected, _ = evidence(tmp_path, closed=True, test_frames_only=True)
    result = audit_run(run, expected)
    assert result['tensor_trace_scope'] == 'test_frames'
    assert result['execution_passed'] and result['launch_closure']['verified']
    assert result['device_eligible_node_count'] == 0
    assert result['nodes'][NODE]['placement_eligible'] is False


def test_lifecycle_trace_closes_execution_without_a_tensor_profiler(tmp_path):
    body = ("x = FixtureTensor('npu:0', 'device', 'acl')\n"
            "assert sys.getprofile() is None\n"
            "subprocess.run([sys.executable, '-c', 'pass'], check=True)")
    run, expected, _ = evidence(tmp_path, body=body, closed=True, lifecycle_only=True)
    result = audit_run(run, expected)
    assert result['tensor_trace_scope'] == 'lifecycle' and result['execution_passed']
    assert result['launch_closure']['verified'] and result['device_eligible_node_count'] == 0
    assert run['node_placement'][NODE]['spawn_events'] == ['subprocess.Popen']
    assert run['node_placement'][NODE]['tensor_observations'] == 0


@pytest.mark.parametrize('mutation', ['header', 'placement', 'foreign_frame'])
def test_rejects_contradictory_test_frame_trace_scope(tmp_path, mutation):
    run, expected, _ = evidence(tmp_path, test_frames_only=True)
    changed = rows(run)
    if mutation == 'header':
        changed[0].pop('tensor_trace_scope')
    elif mutation == 'placement':
        run['node_placement'][NODE].pop('tensor_trace_scope')
    else:
        row = next(row for row in changed if row['event'] == 'tensor_observation')
        row['source'] += '.other'
    replace_rows(run, changed, update_embedded=True)
    with pytest.raises(EvidenceAuditError, match='trace scope'):
        audit_run(run, expected)


@pytest.mark.parametrize('body,qualifies', [
    ("answer = 2 + 2\nassert answer == 4", False),
    ("x = FixtureTensor('npu:0', 'none', 'acl')", False),
    ("x = FixtureTensor('npu:0', 'device', 'acl_legacy')", False),
    ("thread = threading.Thread(target=lambda: None)\nthread.start()\nthread.join()\nx = FixtureTensor('npu:0', 'device', 'acl')", False),
    ("subprocess.run([sys.executable, '-c', 'pass'], check=True)\nx = FixtureTensor('npu:0', 'device', 'acl')", False),
])
def test_host_unmaterialized_legacy_and_workers_remain_ineligible(tmp_path, body, qualifies):
    run, expected, _ = evidence(tmp_path, body=body, closed=True)
    result = audit_run(run, expected)
    assert result['nodes'][NODE]['eligible_for_device_claim'] is qualifies
    assert result['device_eligible_node_count'] == 0


def test_nonzero_launcher_never_grants_device_qualification(tmp_path):
    run, expected, _ = evidence(tmp_path, closed=True)
    run['launcher_exit_code'] = run['exit_code'] = -9
    result = audit_run(run, expected)
    assert result['launch_closure']['verified']
    assert result['execution_passed'] is False
    assert result['nodes'][NODE]['eligible_for_device_claim'] is False


@pytest.mark.parametrize('mutation', ['replace', 'truncate', 'missing-end', 'invalid-json', 'extra-after-end', 'duplicate-key'])
def test_rejects_changed_or_incomplete_raw_jsonl(tmp_path, mutation):
    run, expected, _ = evidence(tmp_path)
    placement = run['node_placement'][NODE]
    path = Path(placement['trace_path'])
    payload = path.read_bytes()
    if mutation == 'replace':
        payload = payload.replace(b'float32', b'float64', 1)
    elif mutation == 'truncate':
        payload = payload[:-1]
        placement['trace_sha256'] = hashlib.sha256(payload).hexdigest()
    elif mutation == 'missing-end':
        payload = b''.join(payload.splitlines(keepends=True)[:-1])
        placement['trace_sha256'] = hashlib.sha256(payload).hexdigest()
    elif mutation == 'invalid-json':
        payload = b'not-json\n'
        placement['trace_sha256'] = hashlib.sha256(payload).hexdigest()
    elif mutation == 'extra-after-end':
        payload += b'{}\n'
        placement['trace_sha256'] = hashlib.sha256(payload).hexdigest()
    else:
        payload = payload.replace(b'{', b'{"event":"fabricated",', 1)
        placement['trace_sha256'] = hashlib.sha256(payload).hexdigest()
    path.write_bytes(payload)
    with pytest.raises(EvidenceAuditError):
        audit_run(run, expected)


@pytest.mark.parametrize('field,value', [
    ('pid', 99), ('pid', True), ('nodeid', 'tests/another.py::test_case'),
    ('observation_index', 999), ('source_sha256', 'b'*64),
    ('source_bound', False), ('qualifies_for_requested_placement', 1),
    ('candidate_var', False), ('dispatch_backend', 'cuda'),
    ('dispatch_backend_raw', 'acl_legacy'), ('dispatch_device', 1),
    ('physical_location', 'none'), ('numel', True), ('numel', 0),
])
def test_rejects_forged_or_contradicted_positive_tensor_rows(tmp_path, field, value):
    run, expected, _ = evidence(tmp_path)
    changed = rows(run)
    row = next(row for row in changed if row['event'] == 'tensor_observation' and row['qualifies_for_requested_placement'])
    row[field] = value
    replace_rows(run, changed)
    with pytest.raises(EvidenceAuditError):
        audit_run(run, expected)


def test_even_resigned_unmaterialized_positive_flags_are_rejected(tmp_path):
    run, expected, _ = evidence(tmp_path, body="x = FixtureTensor('npu:0', 'none', 'acl')")
    changed = rows(run)
    for row in changed:
        if row['event'] == 'tensor_observation':
            row['qualifies_for_requested_placement'] = True
    replace_rows(run, changed)
    with pytest.raises(EvidenceAuditError, match='physical semantics'):
        audit_run(run, expected)


def test_native_npu_label_without_native_npu_storage_is_rejected(tmp_path):
    run, expected, _ = evidence(tmp_path, backend='torch')
    changed = rows(run)
    row = next(row for row in changed if row['event'] == 'tensor_observation' and row['qualifies_for_requested_placement'])
    row['storage_device'] = 'cpu'
    replace_rows(run, changed)
    with pytest.raises(EvidenceAuditError, match='physical semantics'):
        audit_run(run, expected)


@pytest.mark.parametrize('field,value', [
    ('tensors_observed', 100), ('qualifying_tensor_observations', True),
    ('tensor_observations', 100), ('observed_devices', {'npu:0':1}),
    ('physical_locations', {'device':1}), ('spawn_events', ['subprocess.Popen']),
    ('thread_spawn_events', 1), ('threads', []), ('lifecycle_complete', False),
    ('placement_eligible', False), ('device_pass_eligible', False),
    ('worker_scope', 'unobserved_workers'), ('host_only_or_no_qualifying_tensor', True),
])
def test_rejects_main_receipt_counts_and_flags_even_with_updated_embedded_summary(tmp_path, field, value):
    run, expected, _ = evidence(tmp_path)
    run['node_placement'][NODE][field] = value
    replace_rows(run, rows(run), update_embedded=True)
    with pytest.raises(EvidenceAuditError):
        audit_run(run, expected)


def test_rejects_header_test_hash_changed_against_fixed_source_inventory(tmp_path):
    run, expected, _ = evidence(tmp_path)
    changed = rows(run)
    changed[0]['source_sha256'] = 'b'*64
    replace_rows(run, changed)
    with pytest.raises(EvidenceAuditError, match='test source SHA256'):
        audit_run(run, expected)


def test_rejects_source_changed_error_instead_of_trusting_false_pass_flags(tmp_path):
    run, expected, _ = evidence(tmp_path)
    run['node_placement'][NODE]['observation_errors'].append({'error_type':'SourceChanged','paths':['deleted-source.py']})
    replace_rows(run, rows(run), update_embedded=True)
    with pytest.raises(EvidenceAuditError, match='Source changed'):
        audit_run(run, expected)


@pytest.mark.parametrize('mutation', ['remove', 'duplicate', 'root-mismatch', 'embedded-mismatch'])
def test_rejects_missing_duplicate_or_contradicted_lifecycles(tmp_path, mutation):
    run, expected, _ = evidence(tmp_path)
    changed = rows(run)
    phase_index = next(i for i, row in enumerate(changed) if row['event'] == 'lifecycle')
    if mutation == 'remove':
        del changed[phase_index]
    elif mutation == 'duplicate':
        changed.insert(phase_index, copy.deepcopy(changed[phase_index]))
    elif mutation == 'root-mismatch':
        run['reports'][0]['outcome'] = 'failed'
    else:
        changed[-1]['placement']['lifecycle'][0]['outcome'] = 'failed'
    replace_rows(run, changed)
    with pytest.raises(EvidenceAuditError):
        audit_run(run, expected)


@pytest.mark.parametrize('mutation', ['hash', 'content', 'exit', 'missing'])
def test_rejects_changed_worker_receipt_and_final_report_conflicts(tmp_path, mutation):
    run, expected, _ = evidence(tmp_path, closed=True)
    path = Path(run['worker_receipt']['path'])
    if mutation == 'hash':
        path.write_bytes(path.read_bytes() + b' ')
    elif mutation == 'content':
        child = json.loads(path.read_text())
        child['backend'] = 'torch'
        payload = json.dumps(child).encode()
        path.write_bytes(payload)
        run['worker_receipt']['sha256'] = hashlib.sha256(payload).hexdigest()
    elif mutation == 'exit':
        run['worker_reported_exit_code'] = 99
    else:
        del run['worker_receipt']
    with pytest.raises(EvidenceAuditError):
        audit_run(run, expected)


def test_rejects_missing_trace_for_a_reported_execution(tmp_path):
    run, expected, _ = evidence(tmp_path)
    run['collected'].append('tests/test_observed.py::untraced')
    run['reports'].append({'nodeid':'tests/test_observed.py::untraced','when':'call','outcome':'passed'})
    with pytest.raises(EvidenceAuditError, match='no raw observation trace'):
        audit_run(run, expected)


def test_default_source_guard_rejects_a_foreign_upstream_commit(tmp_path):
    run, _, _ = evidence(tmp_path)
    with pytest.raises(EvidenceAuditError, match='another pinned upstream'):
        audit_run(run)


def test_cli_writes_new_external_failure_receipt_and_refuses_overwrite(tmp_path):
    source, output = tmp_path/'bad-run.json', tmp_path/'audit.json'
    source.write_text('{invalid\n', encoding='utf-8')
    assert main(['--input',str(source),'--output',str(output)]) == 1
    receipt = json.loads(output.read_text(encoding='utf-8'))
    assert receipt['audit_status'] == 'rejected' and receipt['device_support_granted'] is False
    assert receipt['input_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        main(['--input',str(source),'--output',str(output)])


def test_cli_rejects_non_utf8_json_instead_of_autodetecting_other_encodings(tmp_path):
    source, output = tmp_path/'utf16.json', tmp_path/'audit.json'
    source.write_bytes(json.dumps({'kind':'official-tests'}).encode('utf-16'))
    assert main(['--input',str(source),'--output',str(output)]) == 1
    receipt = json.loads(output.read_text(encoding='utf-8'))
    assert receipt['audit_status'] == 'rejected' and 'UTF-8' in receipt['error']


@pytest.mark.parametrize('before,after', [(False,False), (0,False), (True,1), (-1,-1),
                                       ('0','0'), (0.0,0.0), (None,None), (0,1)])
def test_candidate_fallback_counters_are_strict_and_no_bad_counter_can_qualify(tmp_path, before, after):
    run, expected, _ = evidence(tmp_path)
    run.update(fallback_before=before, fallback_after=after)
    close_launcher(run, tmp_path/'worker.json')
    result = audit_run(run, expected)
    assert result['fallback_check']['verified'] is False
    assert result['execution_passed'] is False
    assert result['device_eligible_node_count'] == 0


def test_expected_setup_failure_is_preserved_as_incomplete_lifecycle_not_as_a_device_pass(tmp_path):
    run, expected, _ = evidence(tmp_path)
    changed = rows(run)
    changed = [row for row in changed if not (row['event'] == 'lifecycle' and row['when'] == 'call')]
    for row in changed:
        if row['event'] == 'lifecycle' and row['when'] == 'setup':
            row['outcome'] = 'failed'
    phases = [{'when':row['when'], 'outcome':row['outcome'], 'wasxfail':row.get('wasxfail')}
              for row in changed if row['event'] == 'lifecycle']
    placement = run['node_placement'][NODE]
    placement.update(lifecycle=phases, lifecycle_complete=False, device_pass_eligible=False)
    run.update(exit_code=1,reports=[{'nodeid':NODE,**phase} for phase in phases])
    replace_rows(run, changed, update_embedded=True)
    close_launcher(run, tmp_path/'worker.json')
    result = audit_run(run, expected)
    assert result['nodes'][NODE]['trace_integrity_verified'] is True
    assert result['nodes'][NODE]['lifecycle_complete'] is False
    assert result['device_eligible_node_count'] == 0


def test_real_observation_errors_remain_visible_and_ineligible(tmp_path, monkeypatch):
    from test_unit_evidence import FixtureTensor

    def unavailable(self):
        raise RuntimeError('actual metadata query failed')

    monkeypatch.setattr(FixtureTensor, 'location', unavailable)
    run, expected, _ = evidence(tmp_path, body="x = FixtureTensor('npu:0', 'device', 'acl')", closed=True)
    result = audit_run(run, expected)
    assert result['nodes'][NODE]['observation_error_count'] > 0
    assert result['device_eligible_node_count'] == 0
