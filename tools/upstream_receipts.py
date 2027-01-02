"""Create worker evidence and reconcile it with the owning launcher's observations."""
import hashlib
import json
import os
from pathlib import Path
import stat

import argument_inputs
import asset_access
from evidence_io import canonical_json
from upstream_inventory import ROOT


def initial_record(backend, device, nodes, collect_only, profile, argument_state):
    files = {node.split('::', 1)[0]: {
        'collection_outcome': 'not_completed', 'collected_nodes': 0, 'execution': 'not_executed',
    } for node in nodes}
    return {
        'kind': 'official-collection' if collect_only else 'official-tests',
        'backend': backend, 'device': device, 'requested_unit_profile': profile,
        'requested_argument_state': str(Path(argument_state).resolve()) if argument_state else None,
        'collected': [], 'reports': [], 'collection_errors': [], 'selected_nodes': nodes,
        'exit_code': 1, 'file_collection': files, 'selected_file_count': len(files),
    }


def publish(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')


def _read_original(path, label='Worker receipt'):
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f'{label} must be a regular file')
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        payload = stream.read()
        after = os.fstat(stream.fileno())
    for observed in (opened, after, path.lstat()):
        if any(getattr(before, key) != getattr(observed, key)
               for key in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns', 'st_mode')):
            raise ValueError(f'{label} was replaced or changed while reading')
    return payload


def interactive_input(path):
    """Bind the UTF-8 input bytes without putting the text in a receipt or command."""
    path = Path(path).resolve(strict=True)
    if path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError('Interactive input must be an external regular file')
    payload = _read_original(path, 'Interactive input')
    identity = {'path': str(path), 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}
    return identity, payload.decode('utf-8')


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate worker receipt key: ' + key)
        result[key] = value
    return result


def _invalid_number(value):
    raise ValueError('Non-finite worker receipt number: ' + value)


def _parse(payload):
    child = json.loads(payload.decode('utf-8'), object_pairs_hook=_unique, parse_constant=_invalid_number)
    if not isinstance(child, dict):
        raise ValueError('Worker receipt must be an object')
    if type(child.get('exit_code')) is not int:
        raise ValueError('Worker receipt exit code must be an integer')
    reserved = {'worker_reported_exit_code', 'worker_process_exit_code', 'worker_receipt',
                'missing_worker_receipt', 'worker_receipt_error', 'process_control',
                'test_materialization', 'generated_outputs', 'audited_working_directory'}
    if reserved.intersection(child) or any(key.startswith('launcher_') for key in child):
        raise ValueError('Worker receipt contains launcher-only fields')
    return child


def _verify_success(child, launch):
    from runtime_context import installation_receipt_valid
    from unit_profiles import verify_record

    if not installation_receipt_valid(child):
        raise ValueError('Successful worker receipt contradicts installation identity evidence')
    verify_record(child, launch.profile)
    if launch.stdin_input is not None:
        current, _ = interactive_input(launch.stdin_input['path'])
        expected = {'before': current, 'after': current, 'fully_read': True}
        observed = child.get('interactive_input')
        if (current != launch.stdin_input or child.get('kind') != 'official-tests'
                or not isinstance(child.get('collected'), list) or len(child['collected']) != 1
                or canonical_json(observed) != canonical_json(expected)):
            raise ValueError('Interactive input receipt contradicts the launcher input')
    elif 'interactive_input' in child:
        raise ValueError('Worker supplied unrequested interactive input')
    if not asset_access.receipt_valid(
            child, launch.policy, launch.network.get('before'), launch.network.get('after'),
            launch.sealed.get('before'), launch.sealed.get('after')):
        raise ValueError('Successful worker receipt contradicts input access policy evidence')
    argument_inputs.verify_record(dict(child, launcher_argument_state=launch.arguments),
                                  launch.arguments.get('before'))


def _merge_child(record, launch):
    path = launch.worker_output
    if not path.exists() and not path.is_symlink():
        record['missing_worker_receipt'] = True
        return
    digest = None
    try:
        payload = _read_original(path)
        digest = hashlib.sha256(payload).hexdigest()
        child = _parse(payload)
        record.update(child)
        record['worker_reported_exit_code'] = child['exit_code']
        record['exit_code'] = launch.code or child['exit_code']
        if child['exit_code'] == 0:
            _verify_success(child, launch)
    except (ValueError, OSError, KeyError, TypeError, RecursionError) as error:
        launch.code = launch.code or 1
        record.update(exit_code=launch.code, worker_receipt_error=str(error))
    finally:
        record['worker_receipt'] = {'path': str(path), 'sha256': digest}


def summarize(launch):
    """The original worker file is immutable. Preserve process failures and rejected evidence."""
    args = launch.args
    record = initial_record(args.backend, args.device, launch.nodes, args.collect_only,
                            args.profile, args.argument_state)
    record['exit_code'] = launch.code or 1
    _merge_child(record, launch)
    record.update(launcher_unit_profile=launch.profile, launcher_asset_access_policy=launch.policy,
                  launcher_network_assets=launch.network, test_materialization=launch.materialization,
                  launcher_argument_state=launch.arguments, generated_outputs=launch.outputs)
    if args.sealed_input_manifest is not None:
        record['launcher_sealed_inputs'] = launch.sealed
    if launch.process is not None:
        record['worker_process_exit_code'] = launch.process['worker_process_exit_code']
        record['process_control'] = launch.process['process_control']
    if launch.retention_error is not None:
        record['launcher_retention_error'] = launch.retention_error
    if launch.error:
        record.update(launcher_error=launch.error, launcher_error_type=launch.error_type)
    if launch.working_directory is not None:
        record['launcher_working_directory'] = launch.working_directory
        if record.get('worker_receipt'):
            try:
                record['audited_working_directory'] = asset_access.verify_working_directory_record(record)
            except (ValueError, OSError, KeyError, TypeError) as failure:
                launch.code = launch.code or 1
                record['exit_code'] = launch.code
                record.setdefault('worker_receipt_error', str(failure))
    record['launcher_exit_code'] = launch.code
    return record
