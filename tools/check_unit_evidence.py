"""Reopen official-test traces and audit their source, placement and receipts.

This performs no tensor imports, computation, synchronization or support update.
Temporary copied test directories need not survive: their hashes are checked
against the pinned official snapshot. Numerical assertion review, runtime
installation/hardware identity and an independent oracle remain separate gates.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

from evidence_io import canonical_json, file_sha256 as _file_sha


ROOT = Path(__file__).resolve().parents[1]
_BASE = {'event', 'nodeid', 'pid', 'thread_id', 'time_ns'}
_PLATFORMS = {'cpu':'cpu', 'cuda':'cuda', 'rocm':'cuda', 'ascend':'npu'}
_WORLD_NAMES = {'WORLD_SIZE', 'OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'SLURM_NTASKS'}
_TERMINAL_ERRORS = {'ProfilerReplaced', 'ThreadProfilerReplaced'}
_SPAWN_EVENTS = {'subprocess.Popen', 'os.fork', 'os.forkpty', 'os.posix_spawn'}
_DEVICE_PATTERN = re.compile(r'[a-z][a-z0-9_]*(?::\d+)?')
_TEST_FRAME_SCOPE = 'test_frames'
_LIFECYCLE_SCOPE = 'lifecycle'
_LAUNCH_FIELDS = {'launcher_unit_profile', 'launcher_exit_code', 'worker_reported_exit_code', 'worker_receipt',
                  'missing_worker_receipt', 'worker_receipt_error', 'launcher_error'}


class EvidenceAuditError(ValueError):
    """The persisted evidence is incomplete, changed or internally contradicted."""


def _require(condition, message):
    if not condition:
        raise EvidenceAuditError(message)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _digest(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _canonical(value):
    try:
        return canonical_json(value)
    except (TypeError, ValueError) as error:
        raise EvidenceAuditError('Evidence contains a non-JSON value') from error


def _equal(actual, expected, message):
    # JSON's bool/int distinction matters; Python's True == 1 is insufficient.
    if type(actual) is str and type(expected) is str:
        _require(actual == expected, message)
        return
    _require(_canonical(actual) == _canonical(expected), message)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceAuditError('Duplicate JSON object key: ' + key)
        result[key] = value
    return result


def _constant(value):
    raise EvidenceAuditError('Non-finite JSON constant: ' + value)


def _loads(payload):
    try:
        if isinstance(payload, (bytes, bytearray)):
            payload = payload.decode('utf-8')
        return json.loads(payload, object_pairs_hook=_pairs, parse_constant=_constant)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise EvidenceAuditError('Invalid complete UTF-8 JSON evidence') from error


def _interactive_input(record):
    if 'interactive_input' not in record:
        return None
    transcript = record['interactive_input']
    _require(len(record['collected']) == 1, 'Interactive input requires exactly one collected test')
    _require(type(transcript) is dict and set(transcript) == {'before', 'after', 'fully_read'},
             'Invalid interactive input record')
    before = transcript['before']
    _require(type(before) is dict and set(before) == {'path', 'sha256', 'bytes'}
             and type(before['path']) is str and _digest(before['sha256']) and _integer(before['bytes']),
             'Invalid interactive input identity')
    _equal(transcript['after'], before, 'Interactive input changed during execution')
    from upstream_receipts import interactive_input
    current, _ = interactive_input(before['path'])
    _equal(current, before, 'Persisted interactive input differs')
    _require(type(transcript['fully_read']) is bool and (record['exit_code'] != 0 or transcript['fully_read']),
             'Successful interactive test did not consume its transcript')
    return transcript


def _test_file(nodeid):
    _require(type(nodeid) is str and bool(nodeid), 'Missing official node ID')
    name = nodeid.split('::', 1)[0].replace('\\', '/')
    path = PurePosixPath(name)
    _require(name.startswith('tests/') and not path.is_absolute() and '..' not in path.parts
             and path.suffix == '.py', 'Node is not a contained official test path')
    return name


def _source_suffix(path, relative):
    return type(path) is str and path.replace('\\', '/').endswith('/' + relative)


def _source_map(value, label):
    _require(type(value) is dict and bool(value), label + ' must contain source hashes')
    _require(all(type(name) is str and name and _digest(digest) for name, digest in value.items()),
             label + ' contains an invalid source hash')
    return value


def _lifecycle(report):
    _require(type(report) is dict, 'Invalid lifecycle row')
    when, outcome, xfail = report.get('when'), report.get('outcome'), report.get('wasxfail')
    _require(when in ('setup', 'call', 'teardown') and outcome in ('passed', 'failed', 'skipped'),
             'Invalid lifecycle phase/outcome')
    _require(xfail is None or type(xfail) is str, 'Invalid xfail reason')
    return {'when':when, 'outcome':outcome, 'wasxfail':xfail}


def _device(value):
    _require(type(value) is str and _DEVICE_PATTERN.fullmatch(value) is not None,
             'Invalid observed tensor device')
    kind, _, index = value.partition(':')
    return kind, int(index) if index else None


def _tensor(row, backend, platform, sources):
    """Recompute qualification from raw physical facts, never from its flag."""
    _require(type(row.get('source_bound')) is bool, 'Tensor source_bound must be boolean')
    source, digest = row.get('source'), row.get('source_sha256')
    _require(type(source) is str and source, 'Tensor observation has no source')
    if row['source_bound']:
        # The source map was validated before opening the trace. Require the
        # same string on every row, including rows for a source not in the map.
        _require(type(digest) is str and sources.get(source) == digest,
                 'Tensor source digest differs from the source receipt')
    else:
        _require(digest is None and source not in sources, 'Unbound tensor source contradicts its digest')
    _require(row.get('profile_event') in ('call', 'return', 'c_return'), 'Unexpected tensor profiler event')
    _require(type(row.get('function')) is str and bool(row['function']) and _integer(row.get('line')),
             'Tensor observation has an invalid code location')
    shape = row.get('shape')
    _require(type(shape) is list and all(_integer(dim) for dim in shape), 'Invalid observed tensor shape')
    _require(_integer(row.get('numel')) and math.prod(shape) == row['numel'], 'Observed tensor shape/numel contradict')
    _require(type(row.get('requires_grad')) is bool and type(row.get('dtype')) is str and row['dtype']
             and type(row.get('tensor_type')) is str and row['tensor_type'], 'Missing observed tensor identity')
    kind, index = _device(row.get('device'))
    target = _PLATFORMS[platform]
    if backend == 'jittor':
        _require(row.get('candidate_var') is True, 'Candidate observation is not a Jittor Var')
        physical = row.get('physical_location')
        _require(physical in ('cpu', 'device', 'none', 'disk'), 'Invalid candidate physical location')
        dispatch = row.get('dispatch_backend')
        _require(type(dispatch) is str and dispatch, 'Missing actual dispatch backend')
        _equal(row.get('dispatch_backend_raw'), dispatch, 'Raw/canonical dispatch backend contradict')
        ordinal = row.get('dispatch_device')
        _require(_integer(ordinal, -1), 'Invalid actual dispatch ordinal')
        if dispatch not in ('cpu',) and physical == 'device':
            _require(ordinal >= 0, 'Accelerator dispatch has no actual device ordinal')
        if kind == target and index is not None and physical == 'device':
            _require(ordinal == index, 'Logical tensor index differs from physical dispatch ordinal')
        expected_backend = {'ascend':'acl', 'rocm':'rocm'}.get(platform, platform)
        base = kind == target and dispatch == expected_backend and physical == ('cpu' if platform == 'cpu' else 'device')
        state = ('unmaterialized' if physical == 'none' else 'requested_device' if base else
                 'host_boundary' if kind == 'cpu' and target != 'cpu' else 'off_target_or_mismatched_dispatch')
    else:
        _require(row.get('candidate_var') is None, 'Native oracle observation claims a Jittor Var')
        _require(row.get('physical_location') == 'native_storage', 'Native oracle has no native-storage receipt')
        storage_kind, _ = _device(row.get('storage_device'))
        pointer = row.get('storage_pointer')
        _require(_integer(pointer), 'Invalid native storage pointer')
        base = kind == target and storage_kind == target and pointer != 0
        state = 'requested_device' if base else 'host_boundary' if kind == 'cpu' and target != 'cpu' else 'off_target_storage'
    qualifies = bool(base and row['numel'] > 0 and row['source_bound'])
    state = state if row['source_bound'] else 'unbound_observation_source'
    _require(type(row.get('qualifies_for_requested_placement')) is bool,
             'Qualifying flag must be a real boolean')
    _require(row['qualifies_for_requested_placement'] is qualifies,
             'Qualifying flag contradicts actual source/device/physical semantics')
    _equal(row.get('placement_state'), state, 'Observed placement state contradicts physical semantics')
    return qualifies, kind


def _launcher(record):
    receipt = record.get('worker_receipt')
    if receipt is None:
        _require(not any(key in record for key in _LAUNCH_FIELDS),
                 'Launcher report is missing its immutable worker receipt')
        return {'verified':False, 'reason':'Legacy/direct record has no closed launcher/worker receipt'}
    _require(type(receipt) is dict and type(receipt.get('path')) is str and _digest(receipt.get('sha256')),
             'Invalid immutable worker receipt')
    path = Path(receipt['path'])
    _require(path.is_file() and not path.is_symlink(), 'Immutable worker receipt is unavailable or aliased')
    payload = path.read_bytes()
    _require(hashlib.sha256(payload).hexdigest() == receipt['sha256'], 'Immutable worker receipt SHA256 differs')
    child = _loads(payload)
    _require(type(child) is dict and not (set(child) & _LAUNCH_FIELDS)
             and not any(name.startswith('launcher_') for name in child)
             and not set(child).intersection({'process_control', 'worker_process_exit_code', 'generated_outputs',
                                              'audited_working_directory', 'test_materialization'}),
             'Invalid original worker report')
    _require(type(child.get('exit_code')) is int, 'Original worker exit code is not an integer')
    _require(type(record.get('launcher_exit_code')) is int, 'Launcher exit code is not an integer')
    _equal(record.get('worker_reported_exit_code'), child['exit_code'], 'Worker-reported exit code differs')
    for key, value in child.items():
        if key != 'exit_code':
            _require(key in record, 'Final report removed a worker field: ' + key)
            _equal(record[key], value, 'Final report changed an original worker field: ' + key)
    expected_exit = record['launcher_exit_code'] or child['exit_code']
    if expected_exit == 0 and 'process_control' in record:
        control = record['process_control']
        _require(type(control) is dict and control.get('closed') is True and not control.get('remaining_pids')
                 and not control.get('cleanup_errors') and type(record.get('worker_process_exit_code')) is int
                 and record['worker_process_exit_code'] == 0,
                 'Successful launcher contradicts process closure evidence')
    _equal(record.get('exit_code'), expected_exit, 'Final/launcher/worker exit codes contradict')
    _require(not record.get('missing_worker_receipt') and not record.get('worker_receipt_error'),
             'Final report declares a missing or unreadable worker receipt')
    _require(not record.get('launcher_error') or record['launcher_exit_code'] != 0,
             'Successful launcher contradicts its recorded error')
    return {'verified':True, 'path':str(path), 'sha256':receipt['sha256'],
            'launcher_exit_code':record['launcher_exit_code'], 'worker_exit_code':child['exit_code']}


def _audit_node(nodeid, placement, record, expected):
    name = _test_file(nodeid)
    _require(name in expected, 'Node source is absent from the fixed official test inventory: ' + name)
    _require(type(placement) is dict and placement.get('device') == record['device'], 'Node platform differs from its run')
    scope = record.get('tensor_trace_scope')
    _equal(placement.get('tensor_trace_scope'), scope, 'Node tensor trace scope differs from its run')
    _require(_digest(placement.get('trace_sha256')) and type(placement.get('trace_path')) is str,
             'Node has no immutable raw trace reference')
    path = Path(placement['trace_path'])
    _require(path.is_absolute() and path.is_file(), 'Original raw JSONL trace is unavailable')
    _require(_integer(placement.get('pid'), 1) and placement['pid'] == record['pid'], 'Run/node PIDs differ')
    sources = _source_map(placement.get('source_sha256'), 'Node source receipt')
    for source, digest in sources.items():
        matches = [relative for relative in expected if _source_suffix(source, relative)]
        _require(len(matches) <= 1, 'Ambiguous official test source suffix')
        if matches:
            _require(digest == expected[matches[0]], 'Official test source SHA256 changed: ' + matches[0])
    digest = hashlib.sha256()
    header = ending = None
    phases, raw_errors, spawn_events = [], [], []
    devices, physical, foreign = Counter(), Counter(), set()
    row_count = tensor_count = qualifying = thread_spawns = unmaterialized = 0
    threads, clocks = set(), {}
    with path.open('rb') as stream:
        for line in stream:
            row_count += 1
            digest.update(line)
            _require(line.endswith(b'\n'), 'Truncated JSONL trace: final row has no newline')
            row = _loads(line)
            _require(type(row) is dict, 'Raw JSONL row is not an object')
            _require(ending is None, 'Raw trace has records after node_finish')
            _equal(row.get('nodeid'), nodeid, 'Raw trace belongs to another node')
            _require(_integer(row.get('pid'), 1) and row['pid'] == placement['pid'], 'Raw trace PID changed')
            tid, clock = row.get('thread_id'), row.get('time_ns')
            _require(_integer(tid, 1) and _integer(clock), 'Invalid raw thread/time identity')
            _require(clock >= clocks.get(tid, 0), 'Per-thread trace time went backwards')
            clocks[tid] = clock
            threads.add(tid)
            event = row.get('event')
            _require(type(event) is str, 'Raw trace event must be a string')
            if header is None:
                _require(event == 'node_start', 'Raw trace has no node_start header')
                header = row
                _equal(row.get('platform'), record['device'], 'Raw header platform differs')
                _equal(row.get('tensor_trace_scope'), scope, 'Raw header tensor trace scope differs')
                _require(row.get('owner_thread') == tid and type(row.get('owner_thread')) is int,
                         'Header owner thread differs')
                _require(_source_suffix(row.get('source'), name) and row.get('source_sha256') == expected[name]
                         and sources.get(row['source']) == expected[name], 'Header official test source SHA256 differs')
                for field in ('existing_threads', 'existing_child_pids'):
                    values = row.get(field)
                    _require(type(values) is list and all(_integer(value, 1) for value in values)
                             and len(values) == len(set(values)), 'Invalid header worker inventory')
                _require(tid in row['existing_threads'], 'Header omits its owner thread')
            else:
                _require(clock >= header['time_ns'], 'Raw event predates node_start')
            if event == 'tensor_observation':
                _require(scope != _LIFECYCLE_SCOPE, 'Lifecycle-only trace contains a tensor observation')
                if scope == _TEST_FRAME_SCOPE:
                    _require(row.get('source') == header['source'], 'Tensor row exceeds the test-frame trace scope')
                tensor_count += 1
                _require(type(row.get('observation_index')) is int and row['observation_index'] == tensor_count,
                         'Tensor observation index is missing, duplicated or out of order')
                qualifies, kind = _tensor(row, record['backend'], record['device'], sources)
                qualifying += int(qualifies)
                devices[row['device']] += 1
                physical[row['physical_location']] += 1
                if kind not in ('cpu', 'meta', _PLATFORMS[record['device']]):
                    foreign.add(kind)
                unmaterialized += int(row['physical_location'] == 'none')
            elif event == 'lifecycle':
                phases.append(_lifecycle(row))
            elif event == 'observation_error':
                _require(scope != _LIFECYCLE_SCOPE, 'Lifecycle-only trace contains a tensor observation error')
                detail = {key:value for key, value in row.items() if key not in _BASE}
                _require(type(detail.get('error_type')) is str and type(detail.get('message')) is str,
                         'Invalid observation error')
                source, source_digest = detail.get('source'), detail.get('source_sha256')
                _require(type(source) is str and source, 'Observation error has no code source')
                _require((source_digest is None and source not in sources)
                         or (_digest(source_digest) and sources.get(source) == source_digest),
                         'Observation error source digest differs')
                raw_errors.append(detail)
            elif event == 'worker_spawn':
                _require(row.get('audit_event') in _SPAWN_EVENTS, 'Unknown process spawn audit event')
                spawn_events.append(row['audit_event'])
            elif event == 'worker_thread_spawn':
                thread_spawns += 1
            elif event == 'thread_observed':
                _require(tid != header['owner_thread'], 'Extra-thread event uses the owner thread')
            elif event == 'node_finish':
                _require(tid == header['owner_thread'], 'Another thread finalized the node trace')
                _require(clock >= max(clocks.values()), 'node_finish predates another observed event')
                ending = row
            elif event == 'node_start' and row_count == 1:
                pass
            else:
                raise EvidenceAuditError('Unknown or duplicate raw trace event: ' + str(event))
    _require(header is not None and ending is not None, 'Truncated raw trace: missing header or node_finish')
    _require(digest.hexdigest() == placement['trace_sha256'], 'Raw trace SHA256 differs')
    _require(type(placement.get('trace_events')) is int and placement['trace_events'] == row_count,
             'Raw trace event count differs')
    embedded = ending.get('placement')
    _require(type(embedded) is dict, 'node_finish has no embedded placement receipt')
    main = {key:value for key, value in placement.items() if key not in ('trace_sha256', 'trace_events')}
    _equal(embedded, main, 'Main placement differs from node_finish embedded receipt')
    _equal(placement.get('lifecycle'), phases, 'Raw lifecycle differs from the placement receipt')
    _equal(placement.get('tensor_observations'), tensor_count, 'Raw tensor observation count differs')
    _equal(placement.get('qualifying_tensor_observations'), qualifying, 'Raw qualifying count differs')
    _equal(placement.get('observed_devices'), dict(devices), 'Raw device counts differ')
    _equal(placement.get('physical_locations'), dict(physical), 'Raw physical-location counts differ')
    _equal(placement.get('unexpected_accelerator_devices'), sorted(foreign), 'Raw foreign-accelerator inventory differs')
    _equal(placement.get('spawn_events'), spawn_events, 'Raw process-spawn inventory differs')
    _equal(placement.get('thread_spawn_events'), thread_spawns, 'Raw thread-spawn count differs')
    _equal(placement.get('host_only_or_no_qualifying_tensor'), not bool(qualifying), 'Host-only classification contradicts raw tensors')
    errors = placement.get('observation_errors')
    _require(type(errors) is list and len(errors) >= len(raw_errors), 'Observation errors were removed')
    _equal(errors[:len(raw_errors)], raw_errors, 'Raw observation errors differ')
    terminal = errors[len(raw_errors):]
    _require(all(type(error) is dict and error.get('error_type') in _TERMINAL_ERRORS for error in terminal),
             'Source changed or the receipt invents an unbound observation error')
    ids, children = placement.get('threads'), placement.get('child_pids')
    _require(type(ids) is list and all(_integer(value, 1) for value in ids) and ids == sorted(set(ids)),
             'Invalid final thread inventory')
    _require(set(header['existing_threads']) | threads <= set(ids), 'Final receipt omits observed/existing threads')
    _require(type(children) is list and all(_integer(value, 1) for value in children)
             and children == sorted(set(children)) and set(header['existing_child_pids']) <= set(children),
             'Final receipt omits existing child processes')
    worlds = placement.get('configured_world_sizes')
    _require(type(worlds) is dict and not (set(worlds) - _WORLD_NAMES)
             and all(type(value) is str for value in worlds.values()), 'Invalid configured world-size inventory')
    workers = bool(children or spawn_events or thread_spawns or terminal
                   or any(value != '1' for value in worlds.values()) or set(ids) != {header['owner_thread']})
    _equal(placement.get('worker_scope'), 'unobserved_workers' if workers else 'single_process',
           'Worker scope contradicts the raw observation inventory')
    _require(len({phase['when'] for phase in phases}) == len(phases), 'Duplicate lifecycle phase')
    phase_order = {'setup':0, 'call':1, 'teardown':2}
    _require([phase_order[p['when']] for p in phases] == sorted(phase_order[p['when']] for p in phases),
             'Lifecycle phases are out of order')
    complete = ({p['when'] for p in phases} == {'setup', 'call', 'teardown'}
                and all(p['outcome'] == 'passed' and not p['wasxfail'] for p in phases))
    _equal(placement.get('lifecycle_complete'), complete, 'Lifecycle completeness flag contradicts raw reports')
    root_phases = [_lifecycle(report) for report in record['reports'] if report['nodeid'] == nodeid]
    _equal(phases, root_phases, 'Run lifecycle differs from raw node lifecycle')
    observed_count = qualifying if not errors and not foreign and scope is None else 0
    _equal(placement.get('tensors_observed'), observed_count, 'Positive placement count contradicts physical/error evidence')
    eligible = bool(observed_count and not workers)
    _equal(placement.get('placement_eligible'), eligible, 'Placement eligibility contradicts raw evidence')
    _equal(placement.get('device_pass_eligible'), bool(eligible and complete), 'Device-pass flag contradicts raw lifecycle/placement')
    return {'trace_integrity_verified':True, 'trace_path':str(path), 'trace_sha256':digest.hexdigest(),
            'trace_events':row_count, 'test_source':name, 'test_source_sha256':expected[name],
            'tensor_observations':tensor_count, 'qualifying_tensor_observations':qualifying,
            'unmaterialized_tensor_observations':unmaterialized, 'worker_scope':placement['worker_scope'],
            'lifecycle_complete':complete, 'placement_eligible':eligible,
            'node_device_pass_eligible':bool(eligible and complete),
            'host_only_or_no_qualifying_tensor':not bool(qualifying), 'observation_error_count':len(errors)}


def audit_run(record, expected_test_sources=None):
    """Audit persisted traces; return a receipt without granting support.

    With no override, the current locked official snapshot and upstream commit
    are verified. An explicit ``{tests/relative.py: sha256}`` mapping is useful
    for a separately verified source inventory or synthetic host contracts; its
    owner remains responsible for that inventory's provenance.
    """
    _require(type(record) is dict and record.get('kind') == 'official-tests', 'Only executed official-test records have node traces')
    _require(type(record.get('backend')) is str and record['backend'] in ('jittor', 'torch')
             and type(record.get('device')) is str and record['device'] in _PLATFORMS,
             'Missing actual run backend/platform')
    _require(type(record.get('exit_code')) is int and _integer(record.get('pid'), 1), 'Invalid run process/exit identity')
    _require('tensor_trace_scope' not in record or record['tensor_trace_scope'] in (_TEST_FRAME_SCOPE, _LIFECYCLE_SCOPE),
             'Unknown tensor trace scope')
    _require(type(record.get('upstream_commit')) is str and re.fullmatch('[0-9a-f]{40}', record['upstream_commit']) is not None,
             'Missing fixed upstream commit')
    if expected_test_sources is None:
        from upstream_inventory import check
        lock = check()
        _require(record['upstream_commit'] == lock['commit'], 'Run uses another pinned upstream commit')
        expected = {name:digest for name, digest in lock['files_sha256'].items() if name.startswith('tests/') and name.endswith('.py')}
        source_mode = 'pinned_official_snapshot'
    else:
        _require(type(expected_test_sources) is dict, 'Expected official sources must be an explicit hash mapping')
        expected = dict(expected_test_sources)
        source_mode = 'caller_supplied_test_hashes'
    _source_map(expected, 'Expected official tests')
    _require(all(_test_file(name) == name for name in expected), 'Expected source map has noncanonical test paths')
    collected = record.get('collected')
    _require(type(collected) is list and all(type(node) is str for node in collected)
             and len(collected) == len(set(collected)), 'Invalid actual collection inventory')
    reports = record.get('reports')
    _require(type(reports) is list and all(type(row) is dict and row.get('nodeid') in collected for row in reports),
             'Lifecycle reports refer to uncollected nodes')
    _require(type(record.get('collection_errors')) is list, 'Collection error inventory is missing')
    placements = record.get('node_placement')
    _require(type(placements) is dict and placements and set(placements) <= set(collected),
             'No complete execution traces for the actual collection')
    _require({row['nodeid'] for row in reports} <= set(placements), 'Executed node has no raw observation trace')
    try:
        from unit_profiles import verify_record
        unit_profile = verify_record(record)
        from argument_inputs import verify_record as verify_argument_record
        argument_state = verify_argument_record(record)
        from asset_access import verify_alias_record
        directory_aliases = verify_alias_record(record)
        from asset_access import verify_working_directory_record
        working_directory = verify_working_directory_record(record)
        from generated_outputs import verify_record as verify_generated_outputs
        generated_diagnostics = verify_generated_outputs(record)
        transcript = _interactive_input(record)
        if unit_profile is not None:
            from runtime_context import installation_receipt_valid
            _require(installation_receipt_valid(record), 'Unit profile installation identity is invalid')
        framework = record.get('framework_identity')
        if isinstance(framework, dict) and any(
                isinstance(value, dict) and 'source_archive' in value for value in framework.values()):
            from training.protocol_runtime import validate_framework_identity
            from unit_recipe import default_framework_archives
            pin = record.get('framework_source_commit')
            archives = default_framework_archives(pin)
            _require(record['backend'] == 'jittor' and record.get('framework_source_profile') is None
                     and bool(archives), 'Framework archive requires the locked default Jittor unit recipe')
            validate_framework_identity(framework, pin, expected_archives=archives)
    except (ValueError, OSError, KeyError, TypeError) as failure:
        raise EvidenceAuditError(str(failure)) from failure
    launch = _launcher(record)
    nodes = {node:_audit_node(node, placement, record, expected) for node, placement in placements.items()}
    if record['backend'] == 'jittor':
        before, after = record.get('fallback_before'), record.get('fallback_after')
        fallback_verified = _integer(before) and _integer(after) and before == after
        fallback = {'verified':fallback_verified, 'before':before, 'after':after,
                    'reason':None if fallback_verified else 'Missing/non-integer counters or nonzero fallback delta'}
    else:
        fallback_verified = True
        fallback = {'verified':True, 'applicable':False, 'reason':'Native PyTorch oracle has no Jittor fallback counter'}
    execution_passed = (record['exit_code'] == 0 and not record.get('collection_errors')
                        and not record.get('error') and not record.get('error_type')
                        and fallback_verified and set(collected) == set(placements))
    launch_passed = bool(launch['verified'] and launch['launcher_exit_code'] == launch['worker_exit_code'] == 0)
    for node in nodes.values():
        node['eligible_for_device_claim'] = bool(node['node_device_pass_eligible'] and execution_passed and launch_passed)
    return {'schema_version':1, 'kind':'official-test-trace-audit', 'audit_status':'integrity_verified',
            **({'interactive_input': transcript} if transcript is not None else {}),
            **({'tensor_trace_scope':record['tensor_trace_scope']} if 'tensor_trace_scope' in record else {}),
            'backend':record['backend'], 'device':record['device'], 'upstream_commit':record['upstream_commit'],
            'expected_source_mode':source_mode, 'launch_closure':launch, 'execution_passed':execution_passed,
            'fallback_check':fallback, 'unit_profile':unit_profile, 'argument_state_input':argument_state,
            'input_directory_aliases':directory_aliases,
            'input_working_directory':working_directory,
            'generated_outputs':generated_diagnostics,
            'node_count':len(nodes), 'device_eligible_node_count':sum(node['eligible_for_device_claim'] for node in nodes.values()),
            'nodes':nodes, 'device_support_granted':False,
            'auditor_sha256':_file_sha(__file__),
            'scope':'Raw trace/source/placement integrity only. Runtime installation/hardware identity, numerical assertion review and independent native oracle remain separate acceptance gates.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Original final official execution JSON')
    parser.add_argument('--output', type=Path, required=True, help='New external audit receipt; never overwritten')
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists() or output == ROOT or ROOT in output.parents:
        parser.error('Output must be a new file outside the integration checkout')
    result, status = {'device_support_granted':False, 'input_path':str(args.input.resolve())}, 1
    try:
        payload = args.input.read_bytes()
        result['input_sha256'] = hashlib.sha256(payload).hexdigest()
        result = audit_run(_loads(payload))
        result['input_path'] = str(args.input.resolve())
        result['input_sha256'] = hashlib.sha256(payload).hexdigest()
        status = 0
    except (EvidenceAuditError, OSError) as error:
        result.update(kind='official-test-trace-audit', audit_status='rejected',
                      error_type=type(error).__name__, error=str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'audit_status':result['audit_status'], 'device_support_granted':False,
                      'output':str(output)}, ensure_ascii=False))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
