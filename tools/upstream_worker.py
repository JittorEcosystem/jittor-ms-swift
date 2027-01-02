"""Inside the isolated test worker, observe setup, pytest and teardown separately."""
from contextlib import contextmanager
from dataclasses import dataclass
from io import StringIO
import json
import os
from pathlib import Path
import sys

import argument_inputs
import asset_access
from upstream_inventory import LIBRARY, ROOT
from upstream_receipts import initial_record, interactive_input, publish


def has_real_pass(reports):
    return any(r["when"] == "call" and r["outcome"] == "passed" and not r.get("wasxfail") for r in reports)


def run_interactive_pytest(pytest, arguments, plugin, expected, record):
    """Feed exactly one test without changing the inputs of ordinary runs."""
    class SingleTest:
        def pytest_collection_finish(self, session):
            if len(session.items) != 1:
                raise pytest.UsageError('Interactive input requires exactly one collected test')

    before, text = interactive_input(expected['path'])
    if before != expected:
        raise ValueError('Interactive input changed before execution')
    receipt = record['interactive_input'] = {'before': before, 'fully_read': False}
    original_stdin = sys.stdin
    try:
        with StringIO(text) as stream:
            sys.stdin = stream
            status = int(pytest.main(['--capture=no', *arguments], plugins=[plugin, SingleTest()]))
            receipt['fully_read'] = stream.tell() == len(text)
            return status
    finally:
        sys.stdin = original_stdin
        receipt['after'], _ = interactive_input(before['path'])
        if receipt['after'] != before:
            raise ValueError('Interactive input changed during execution')


def _pytest_observer(record, tracer, active_torch, seed):
    import random
    import numpy as np
    import pytest

    class Evidence:
        def pytest_collection_finish(self, session):
            record['collected'] = [item.nodeid for item in session.items]
            for name, file_record in record['file_collection'].items():
                selected = [node for node in record['collected'] if node.split('::', 1)[0] == name]
                file_record['collected_nodes'] = len(selected)
                if not selected and file_record['collection_outcome'] == 'passed':
                    file_record['execution'] = 'no_pytest_nodes; script entry requires separate execution'

        def pytest_collectreport(self, report):
            if report.nodeid in record['file_collection']:
                record['file_collection'][report.nodeid]['collection_outcome'] = report.outcome
            if report.failed:
                record['collection_errors'].append({'nodeid': report.nodeid, 'error': str(report.longrepr)})

        def pytest_runtest_logreport(self, report):
            name = report.nodeid.split('::', 1)[0]
            if name in record['file_collection']:
                record['file_collection'][name]['execution'] = 'attempted'
            record['reports'].append({'nodeid': report.nodeid, 'when': report.when,
                'outcome': report.outcome, 'wasxfail': getattr(report, 'wasxfail', None),
                'detail': str(report.longrepr) if report.longrepr else None})
            if tracer is not None:
                tracer.record_lifecycle(report.nodeid, report.when, report.outcome, getattr(report, 'wasxfail', None))

        @pytest.hookimpl(hookwrapper=True, tryfirst=True)
        def pytest_runtest_protocol(self, item, nextitem):
            random.seed(seed)
            np.random.seed(seed)
            active_torch.manual_seed(seed)
            tracer.start(item.nodeid)
            try:
                yield
            finally:
                tracer.finish(item.nodeid)

    return Evidence()


@dataclass(frozen=True)
class WorkerOptions:
    backend: str
    device: str
    nodes: list
    collect_only: bool
    default_device: bool
    seed: int
    allow_network_assets: bool
    asset_manifest: str | None
    profile: str | None
    argument_state: str | None
    working_directory_inputs: dict | None
    sealed_input_manifest: str | None
    test_frames_only: bool
    lifecycle_only: bool
    stdin_input: dict | None = None

    def policy(self):
        return asset_access.policy(self.allow_network_assets, self.asset_manifest,
                                   sealed_input_manifest=self.sealed_input_manifest)

    def argument_input(self, binding):
        inputs = argument_inputs.capture(self.argument_state, self.backend, self.device, self.nodes,
                                         binding, self.default_device)
        return argument_inputs.verify_materialized(Path.cwd(), inputs)

    def inventory(self, record, phase):
        if self.allow_network_assets:
            inventory = asset_access.working_directory_inventory
            assets = record.get('network_assets_' + phase, {})
        elif self.sealed_input_manifest is not None:
            inventory = asset_access.model_working_directory_inventory
            assets = record.get('sealed_inputs_' + phase, {})
        else:
            raise ValueError('External test working directory requires a live or sealed input manifest')
        return inventory(Path.cwd(), assets, expected=self.working_directory_inputs)


def _open_inputs(options, record):
    from unit_profiles import resolve

    config = json.loads((ROOT / 'compatibility.json').read_bytes())
    _, binding = resolve(config, options.profile, options.nodes, backend=options.backend)
    record.update(unit_profile=binding, unit_profile_after=binding)
    configuration = record['execution_configuration']
    configuration['unit_profile'] = binding
    if options.stdin_input is not None and (options.collect_only or len(options.nodes) != 1):
        raise ValueError('Interactive input requires one file or node and execution')
    if options.argument_state is not None:
        if options.collect_only:
            raise ValueError('Argument state is for original constructor execution, not collection')
        record['argument_state_before'] = options.argument_input(binding)
        configuration['argument_state_input'] = record['argument_state_before']
    record['asset_access_policy_before'] = options.policy()
    configuration['asset_access_policy'] = record['asset_access_policy_before']
    if options.allow_network_assets:
        record['network_assets_before'] = asset_access.snapshot(options.asset_manifest)
        if not record['network_assets_before']['verified']:
            raise ValueError('External input manifest failed before execution')
    if options.sealed_input_manifest is not None:
        record['sealed_inputs_before'] = asset_access.snapshot(options.sealed_input_manifest)
        if not record['sealed_inputs_before']['verified']:
            raise ValueError('Offline sealed input manifest failed before execution')
    if options.working_directory_inputs is not None:
        before = options.inventory(record, 'before')
        record['working_directory'] = dict(before, before=before, after=None)


def _pytest_arguments(work, options):
    arguments = ['-c', str(work / 'pytest.ini'), '--confcutdir', str(work),
                 '--import-mode=importlib', '-p', 'no:cacheprovider', '-q', '-ra', '--continue-on-collection-errors']
    if options.collect_only:
        arguments.append('--collect-only')
    return arguments + options.nodes


def _run_pytest(options, record, evidence, check, verify_assets):
    from runtime_context import runtime
    from device_runtime import tensor_device
    from unit_evidence import NodeEvidence
    import pytest

    lock = check()
    record['upstream_commit'] = lock['commit']
    work = Path.cwd()
    record['test_asset_sources_before'] = verify_assets(work, options.nodes)
    identity = {}
    tracer = None
    runtime_args = {'profile': options.profile, 'selected_nodes': options.nodes} if options.profile is not None else {}
    try:
        with runtime(options.backend, options.device, LIBRARY, lock['version'], identity, **runtime_args) as (
                active_torch, jt, identity):
            record.update(identity)
            scope = ({'lifecycle_only': True} if options.lifecycle_only else
                     {'test_frames_only': True} if options.test_frames_only else {})
            tracer = NodeEvidence(active_torch, jt, options.device, evidence.with_suffix('.traces'), work / 'tests',
                                  **scope)
            observer = _pytest_observer(record, tracer, active_torch, options.seed)
            if options.default_device:
                previous = active_torch.get_default_device()
            completed = False
            try:
                if options.default_device:
                    active_torch.set_default_device(tensor_device(options.device))
                arguments = _pytest_arguments(work, options)
                if options.stdin_input is None:
                    status = int(pytest.main(arguments, plugins=[observer]))
                else:
                    status = run_interactive_pytest(pytest, arguments, observer, options.stdin_input, record)
                record['pytest_exit_code'] = status
                completed = True
            finally:
                if options.default_device:
                    try:
                        active_torch.set_default_device(previous)
                    except Exception as error:
                        record['device_restore_error'] = {'error_type': type(error).__name__, 'error': str(error)}
                        if completed:
                            raise
            if status == 0 and options.stdin_input is not None and not record['interactive_input']['fully_read']:
                raise ValueError('Interactive test returned before consuming the complete transcript')
            record['placement_scope'] = ('Observed test tensors only; empty, unmaterialized and unbound '
                                         'worker traces cannot grant device support.')
            if not record['collected'] or (not options.collect_only and not has_real_pass(record['reports'])):
                status = status or 5
        return status
    finally:
        # Runtime teardown can add facts and then raise. Retain those facts.
        record.update(identity)
        if tracer is not None:
            record['node_placement'] = tracer.placements


@contextmanager
def _observe(record, errors, category):
    """Attempt every closing check and keep the original execution error primary."""
    try:
        yield
    except Exception as failure:
        errors.append(failure)
        facts = {'error_type': type(failure).__name__, 'error': str(failure)}
        record.setdefault(category, []).append(facts)
        record['exit_code'] = 1
        if 'error_type' not in record:
            record.update(facts)


def _close_inputs(options, record, errors):
    if options.argument_state is not None:
        with _observe(record, errors, 'argument_state_errors'):
            record['argument_state_after'] = options.argument_input(record.get('unit_profile'))
            if record['argument_state_before'] != record['argument_state_after']:
                raise ValueError('Original argument input changed during execution')
    with _observe(record, errors, 'network_asset_errors'):
        record['asset_access_policy_after'] = options.policy()
        if options.allow_network_assets:
            record['network_assets_after'] = asset_access.snapshot(
                options.asset_manifest, record.get('network_assets_before'))
        if options.sealed_input_manifest is not None:
            record['sealed_inputs_after'] = asset_access.snapshot(
                options.sealed_input_manifest, record.get('sealed_inputs_before'))
        if options.working_directory_inputs is not None:
            with _observe(record, errors, 'working_directory_errors'):
                after = options.inventory(record, 'after')
                record['working_directory']['after'] = after
                if record['working_directory']['before'] != after:
                    raise ValueError('External test working-directory input changed during execution')
        if not asset_access.receipt_valid(record, record.get('asset_access_policy_before')):
            raise ValueError('Input access policy or asset identity changed during execution')


def _close_sources(options, record, errors, verify_assets, measure, check_sources):
    with _observe(record, errors, 'test_asset_errors'):
        record['test_asset_sources_after'] = verify_assets(
            Path.cwd(), options.nodes, expected=record.get('test_asset_sources_before'))
    record['measurement_source_sha256'] = {}
    with _observe(record, errors, 'measurement_source_errors'):
        record['measurement_source_sha256'] = measure(record.get('unit_profile'))
    with _observe(record, errors, 'test_asset_errors'):
        sources = check_sources()['source_sha256']
        if record.get('test_asset_sources_after', {}).get('source_sha256', sources) != sources:
            raise ValueError('Test asset sources changed during final measurement')
        record['measurement_source_sha256'].update(sources)


def run(options, path, *, check, verify_assets, measure, check_sources):
    if path.exists() or path == ROOT or ROOT in path.parents:
        raise ValueError('Evidence must be a new external file')
    record = initial_record(options.backend, options.device, options.nodes, options.collect_only,
                            options.profile, options.argument_state)
    record.update(seed=options.seed, default_device_scope=bool(options.default_device),
                  interpreter=sys.executable, pid=os.getpid())
    if options.test_frames_only or options.lifecycle_only:
        from unit_evidence import LIFECYCLE_SCOPE, TEST_FRAME_SCOPE
        record['tensor_trace_scope'] = LIFECYCLE_SCOPE if options.lifecycle_only else TEST_FRAME_SCOPE
    record['execution_configuration'] = {name: os.environ.get(name) for name in (
        'DISABLE_MULTIPROCESSING', 'JT_BACKEND', 'use_parallel_op_compiler', 'ASCEND_RT_VISIBLE_DEVICES',
        'JT_NO_SIGNAL_HANDLER', 'PYTHONFAULTHANDLER')}
    flags = {name: os.environ.get(name) for name in asset_access.OFFLINE_FLAGS}
    work = Path.cwd()
    errors = []
    os.environ.update(asset_access.offline_environment(options.allow_network_assets))
    try:
        _open_inputs(options, record)
        record['exit_code'] = _run_pytest(options, record, path, check, verify_assets)
    except BaseException as failure:
        record.update(error=str(failure), error_type=type(failure).__name__, exit_code=1)
        raise
    finally:
        try:
            with _observe(record, errors, 'working_directory_errors'):
                try:
                    changed = Path.cwd() != work
                except FileNotFoundError:
                    changed = True
                if changed:
                    os.chdir(work)
                    raise ValueError('Worker changed its working directory during execution')
            _close_inputs(options, record, errors)
        finally:
            for name, value in flags.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        _close_sources(options, record, errors, verify_assets, measure, check_sources)
        publish(path, record)
    if errors:
        raise errors[0]
    return record['exit_code']
