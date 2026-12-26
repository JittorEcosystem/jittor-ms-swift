"""Materialize real SDK argument state for reviewed constructor smoke tests.

The original directory spelling contains ``mcore``. This input contains only
SDK-serialized arguments, never model weights or a usable training checkpoint.
All accepted producers are bound to retained original artifacts in a tracked
profile. No SDK is imported and no JSON argument fields are synthesized.
"""
import hashlib
from importlib.metadata import PathDistribution
import json
from pathlib import Path

from asset_access import _external, _file
from runtime_context import _path_installation_identity
import upstream_inventory

ROOT = Path(__file__).resolve().parents[1]
PROFILE_LOCK = ROOT / 'support/argument-input-profiles.json'
KIND = 'genuine-megatron-argument-input-v1'
_ARTIFACTS = frozenset(('producer', 'completion', 'installation_before',
    'installation_after', 'installation_before_bootstrap', 'bootstrap',
    'metadata_before', 'metadata_after', 'model_source', 'terminal',
    'submission', 'batch', 'generator', 'root_verification', 'fresh_main'))
_TEXT_ARTIFACTS = frozenset(('batch', 'generator'))


def _require(condition, message):
    if not condition:
        raise ValueError('Argument-state input: ' + message)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def _constant(value):
    raise ValueError('Argument-state input: non-finite JSON constant ' + value)


def _read(path):
    path = Path(path)
    before = _file(path)
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == before['sha256']
             and _file(path) == before, 'file changed while reading')
    return before, json.loads(raw.decode('utf-8'), object_pairs_hook=_unique,
                              parse_constant=_constant)


def _reference(item):
    _require(type(item) is dict and set(item) == {'path', 'sha256'}
             and type(item['path']) is str and Path(item['path']).is_absolute(),
             'invalid external artifact reference')
    path = _external(item['path'])
    facts = _file(path)
    _require(facts['sha256'] == item['sha256'], 'external artifact changed')
    return path, facts


def _profile(profile_id):
    facts, lock = _read(PROFILE_LOCK)
    _, results = _read(ROOT / 'support/results.json')
    guard = results.get('workflow_tool_sha256', {})
    _require(guard.get('support/argument-input-profiles.json') == facts['sha256']
             and guard.get('tools/argument_inputs.py') == _file(Path(__file__))['sha256'],
             'input declaration/tool differs from source guard')
    _require(type(lock.get('schema_version')) is int and lock['schema_version'] == 1,
             'invalid profile schema')
    profile = lock.get('profiles', {}).get(profile_id)
    _require(type(profile) is dict
             and profile.get('format') == 'swift-megatron-argument-state-v4'
             and set(profile.get('artifacts_sha256', {})) == _ARTIFACTS,
             'unknown or incomplete producer profile')
    return profile, facts['sha256']


def _artifacts(manifest, profile):
    references = manifest.get('artifacts')
    _require(type(references) is dict and set(references) == _ARTIFACTS,
             'incomplete original producer artifacts')
    documents, bindings = {}, {}
    for name in sorted(_ARTIFACTS):
        path, facts = _reference(references[name])
        _require(facts['sha256'] == profile['artifacts_sha256'][name],
                 'artifact differs from reviewed producer: ' + name)
        bindings[name] = {'path': str(path), 'sha256': facts['sha256']}
        if name not in _TEXT_ARTIFACTS:
            read_facts, documents[name] = _read(path)
            _require(read_facts == facts, 'artifact binding changed')
    return documents, bindings


def _producer(documents, profile, bindings):
    producer, complete = documents['producer'], documents['completion']
    _require(producer.get('status') == complete.get('status') == 'argument_snapshot_produced'
             and producer.get('producer_body_completed') is True
             and complete.get('producer_completed') is True
             and producer.get('installation_identity_verified') is True
             and complete.get('installation_unchanged') is True
             and not producer.get('error') and producer.get('policy_events') == []
             and producer.get('guard_errors') == [] and complete.get('final_guard_errors') == []
             and complete.get('before_pip_exit_code') == complete.get('after_pip_exit_code') == 0,
             'producer did not complete its full guards')
    _require(producer.get('source_commit') == complete.get('source_commit') == profile['producer_source_commit']
             and complete.get('script_sha256') == bindings['generator']['sha256'],
             'producer source/script differs')
    for field in ('model_loaded', 'tokenizer_loaded', 'dataset_loaded', 'engine_started',
                  'is_weights_checkpoint', 'official_tests_executed', 'training_executed',
                  'device_support_granted', 'default_device_requested'):
        _require(producer.get(field) is False, 'producer scope differs: ' + field)
    launch = complete.get('launch', {})
    process = launch.get('process_control', {})
    _require(type(launch.get('returncode')) is int and launch['returncode'] == 0
             and type(launch.get('worker_process_exit_code')) is int and launch['worker_process_exit_code'] == 0
             and process.get('closed') is True and process.get('remaining_pids') == []
             and process.get('cleanup_errors') == [] and process.get('worker_pid') == producer.get('pid'),
             'producer process scope did not close')
    terminal, submission = documents['terminal'], documents['submission']
    job = profile['job']
    _require(type(job) is int and terminal.get('job') == submission.get('job') == job
             and terminal.get('state') == 'COMPLETED' and terminal.get('query_exit_code') == 0
             and 'JobId=' + str(job) + ' ' in terminal.get('actual_scheduler_response', '')
             and 'ExitCode=0:0' in terminal.get('actual_scheduler_response', '')
             and submission.get('batch_sha256') == bindings['batch']['sha256']
             and Path(submission.get('batch_copy', '')).resolve() == Path(bindings['batch']['path']),
             'producer scheduler/submission binding differs')
    root = documents['root_verification']
    _require(root.get('status') == 'passed' and root.get('job') == job
             and root.get('is_weights_checkpoint') is False and root.get('official_tests_run') is False
             and root.get('producer', {}).get('sha256') == bindings['producer']['sha256']
             and root.get('controller', {}).get('sha256') == bindings['completion']['sha256']
             and root.get('terminal', {}).get('sha256') == bindings['terminal']['sha256'],
             'independent producer close differs')
    _require(producer.get('profile_coverage_active_at_body_end') is True,
             'producer entry coverage was lost')
    return producer


def _installation(documents, profile, producer):
    before, after = documents['installation_before'], documents['installation_after']
    _require(type(before) is dict and before == after
             and producer.get('installation_after') == [after, {}],
             'complete post-bootstrap installation identity changed')
    _require(producer.get('expected_versions') == profile['installation_versions']
             and profile['installation_versions'].get('trl') == '0.26.2',
             'producer companion versions differ')
    for name, version in profile['installation_versions'].items():
        _require(before.get(name, {}).get('version') == version, 'producer version differs: ' + name)
    for name, identity in before.items():
        if identity is None:
            continue
        candidates = identity.get('distribution_candidates')
        _require(type(candidates) is list and candidates, 'missing physical metadata candidates')
        for candidate in candidates:
            directory = Path(candidate['metadata_directory']['path'])
            _require(directory.is_absolute()
                     and _path_installation_identity(name, PathDistribution(directory)) == candidate,
                     'retained physical installation changed: ' + name)
    for name in ('jittor', 'jittor-compat', 'jittor-ms-swift', 'jittor-ms-swift-modern-unit-recipe'):
        _require(before.get(name) is None, 'producer inherited candidate distribution')
    bootstrap = documents['bootstrap']
    _require(bootstrap.get('framework_or_sdk_imported') is False
             and bootstrap.get('initial_and_baseline_claimed_equal') is False,
             'explicit pre-SDK bootstrap boundary is missing')
    source = Path(before['ms-swift']['installation_root']['resolved_path']) / 'swift'
    expected = upstream_inventory.expected_payload()
    _require(len(expected) == profile['upstream_files']
             and upstream_inventory.check()['commit'] == profile['upstream_commit']
             and producer.get('swift_source_before_sha256') == producer.get('swift_source_after_sha256') == expected
             and upstream_inventory.inventory(source, ignore_bytecode=True) == expected,
             'complete original installed Swift source differs')


def capture(manifest_path, backend, device, nodes, unit_profile, default_device=False):
    """Validate retained provenance without importing a framework or SDK."""
    path = _external(manifest_path)
    manifest_facts, manifest = _read(path)
    _require(type(manifest) is dict and type(manifest.get('schema_version')) is int and manifest['schema_version'] == 1
             and manifest.get('kind') == KIND, 'unknown manifest kind/schema')
    profile, lock_sha = _profile(manifest.get('profile_id'))
    _require(default_device is False and backend in profile['allowed_backends'] and device in profile['allowed_devices']
             and nodes == [profile['consumer_file']]
             and type(unit_profile) is dict and unit_profile.get('name') == profile['required_unit_profile'],
             'only the complete reviewed Native argument smoke file may consume this state')
    original = ROOT / 'upstream/snapshot' / profile['consumer_file']
    _require(_file(original)['sha256'] == profile['consumer_sha256'], 'original consumer changed')
    documents, bindings = _artifacts(manifest, profile)
    producer = _producer(documents, profile, bindings)
    _installation(documents, profile, producer)
    argument_path, argument_facts = _reference(manifest.get('argument_file'))
    _require({key: argument_facts[key] for key in ('bytes', 'sha256')} == profile['argument_file']
             and argument_facts['sha256'] == producer.get('args_file', {}).get('sha256')
             and str(argument_path) == producer.get('args_file', {}).get('resolved_path'),
             'original SDK-serialized argument bytes differ')
    _, arguments = _read(argument_path)
    config_dir = Path(producer['model_config_directory'])
    _require(config_dir.is_absolute() and str(config_dir) == arguments.get('model')
             and arguments.get('mcore_model') is None and arguments.get('skip_megatron_init') is True
             and type(arguments.get('train_iters')) is type(arguments.get('tensor_model_parallel_size')) is int
             and arguments['train_iters'] == arguments['tensor_model_parallel_size'] == 1
             and arguments.get('hub_token') is None, 'serialized argument role differs')
    model = documents['model_source']
    _require(model.get('repository') == profile['model_repository']
             and model.get('resolved_commit') == producer.get('resolved_model_commit') == profile['model_commit'],
             'original model configuration source differs')
    _require({file.name for file in config_dir.iterdir()} == set(profile['config_payloads']),
             'unknown/missing configuration payload or weights')
    config_files = {}
    for name, expected in profile['config_payloads'].items():
        file = config_dir / name
        facts, value = _read(file)
        raw = file.read_bytes()
        _require({key: facts[key] for key in ('bytes', 'sha256')} == {key: expected[key] for key in ('bytes', 'sha256')}
                 and hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest() == expected['git_blob_sha1'],
                 'configuration content differs')
        _require(facts['resolved_path'] == producer['config_files_before'][name]['resolved_path'],
                 'configuration link binding differs')
        config_files[name] = facts
    return dict(kind=KIND, manifest_path=str(path), manifest_sha256=manifest_facts['sha256'],
                profile_id=manifest['profile_id'], profile_lock_sha256=lock_sha,
                selected_nodes=list(nodes), backend=backend, device=device,
                input_type=profile['input_type'], is_weights_checkpoint=False,
                relative_directory=profile['relative_directory'], artifacts=bindings,
                argument_file=dict(path=str(argument_path), **{k: argument_facts[k] for k in ('bytes', 'sha256')}),
                config_files=config_files, device_support_granted=False)


def verify_materialized(destination, receipt):
    destination = Path(destination).resolve()
    relative = Path(receipt['relative_directory'])
    _require(len(relative.parts) == 1 and not relative.is_absolute()
             and relative.name not in ('', '.', '..') and ':' not in relative.name
             and '\\' not in relative.name, 'invalid materialization directory')
    target = destination / relative
    _require(not target.is_symlink() and target.is_dir()
             and {file.name for file in target.iterdir()} == {'args.json'},
             'materialized argument directory differs')
    file = target / 'args.json'
    _require(not file.is_symlink() and _file(file)['sha256'] == receipt['argument_file']['sha256']
             and _file(file)['bytes'] == receipt['argument_file']['bytes'],
             'materialized SDK argument bytes differ')
    return dict(receipt, materialized_directory=str(target),
                copied_files={'args.json': receipt['argument_file']['sha256']})


def materialize(destination, receipt):
    """Copy the original SDK bytes into a new directory beside original tests."""
    destination = Path(destination)
    _require(destination.is_dir() and not destination.is_symlink()
             and not destination.resolve().is_relative_to(ROOT.resolve()),
             'materialization must stay outside the checkout')
    relative = Path(receipt['relative_directory'])
    _require(len(relative.parts) == 1 and not relative.is_absolute()
             and relative.name not in ('', '.', '..') and ':' not in relative.name
             and '\\' not in relative.name, 'invalid materialization directory')
    target = destination / relative
    _require(not target.exists() and not target.is_symlink(), 'argument directory already exists')
    source = Path(receipt['argument_file']['path'])
    raw = source.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == receipt['argument_file']['sha256'],
             'argument source changed before copy')
    target.mkdir()
    with (target / 'args.json').open('xb') as stream:
        _require(stream.write(raw) == len(raw), 'incomplete argument copy')
    return verify_materialized(destination, receipt)


def verify_record(record, expected=None):
    """Reopen retained inputs and check parent/worker materialization bindings.

    Temporary copied tests may already be removed by the launcher. Their
    before/after identities are source-bound receipts, as for other original
    test assets; the retained producer/config/argument bytes are reopened now.
    """
    requested = record.get('requested_argument_state')
    labels = ('argument_state_before', 'argument_state_after')
    launcher = record.get('launcher_argument_state', {})
    configuration = record.get('execution_configuration', {})
    if requested is None:
        _require(all(record.get(label) is None for label in labels)
                 and launcher in ({}, None)
                 and configuration.get('argument_state_input') is None,
                 'unrequested argument input evidence')
        return None
    _require(type(requested) is str and Path(requested).is_absolute(),
             'requested argument manifest must be an absolute path')
    _require(record.get('kind') == 'official-tests'
             and record.get('default_device_scope') is False,
             'argument state requires complete original construction execution')
    fresh = capture(requested, record['backend'], record['device'],
                    record.get('selected_nodes'), record.get('unit_profile'),
                    record['default_device_scope'])
    measured = record.get('measurement_source_sha256', {})
    _require(measured.get('tools/argument_inputs.py') == _file(Path(__file__))['sha256']
             and measured.get('support/argument-input-profiles.json') == fresh['profile_lock_sha256'],
             'argument input observer sources are not bound')
    before, after = (record.get(label) for label in labels)
    _require(type(before) is dict and before == after, 'worker argument input changed')
    copied = {key: before.get(key) for key in ('materialized_directory', 'copied_files')}
    _require({key: value for key, value in before.items() if key not in copied} == fresh,
             'worker input contradicts retained producer state')
    directory = copied['materialized_directory']
    _require(type(directory) is str and Path(directory).is_absolute()
             and Path(directory).name == fresh['relative_directory']
             and copied['copied_files'] == {'args.json': fresh['argument_file']['sha256']},
             'worker copy binding differs')
    _require(type(launcher) is dict and launcher == {'before': before, 'after': after}
             and configuration.get('argument_state_input') == before,
             'parent/worker argument input binding differs')
    if expected is not None:
        _require(before == expected, 'worker input differs from parent preparation')
    return before
