"""Run selected unchanged official tests with explicit backend/device evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import tempfile
from contextlib import nullcontext
from upstream_inventory import ROOT, SNAPSHOT, LIBRARY, check
from worker_process import run_worker
from test_materializer import materialize_tests, verify_materialized_assets, check_sources
import asset_access
import argument_inputs
import generated_outputs

def selection(suite, node, all_official=False):
    suites = json.loads((ROOT / 'support/upstream-suites.json').read_text())['suites']
    if all_official:
        from upstream_inventory import catalog
        nodes = catalog()['official_test_files']
    else:
        nodes = suites[suite]['nodes'] if suite else node
    if not nodes:
        raise ValueError('Choose --suite or at least one --node')
    prefix = check()['test_directory'] + '/'
    for value in nodes:
        file = value.split('::')[0]
        if not file.startswith(prefix) or '..' in Path(file).parts or not (SNAPSHOT / file).is_file():
            raise ValueError('Only contained official test nodes are accepted: ' + value)
    return nodes

def has_real_pass(reports):
    return any(r["when"] == "call" and r["outcome"] == "passed" and not r.get("wasxfail") for r in reports)


def seed_value(value):
    value = int(value)
    if not 0 <= value < 2**32:
        raise argparse.ArgumentTypeError('seed must fit PYTHONHASHSEED and NumPy: 0 through 2**32-1')
    return value

def measurement_sources(binding):
    """Measure the actual workflow; Native null integration has no payload."""
    result = {}
    if isinstance(binding, dict):
        from unit_integration import source_inventory, SOURCE as integration_tool
        integration = binding['declaration']['integration']
        if integration is not None:
            result.update(source_inventory(integration))
        elif binding.get('integration_source_sha256') != {}:
            raise ValueError('Native selection has a nonempty integration inventory')
        result[integration_tool] = hashlib.sha256((ROOT/integration_tool).read_bytes()).hexdigest()
    for source in (Path(__file__), ROOT/'tools/runtime_context.py', ROOT/'tools/runtime_projection.py', ROOT/'tools/device_runtime.py', ROOT/'tools/unit_evidence.py', ROOT/'tools/unit_recipe.py', ROOT/'tools/worker_process.py', ROOT/'tools/posix_worker.py', ROOT/'tools/test_materializer.py', ROOT/'tools/asset_access.py', ROOT/'tools/processor_inputs.py', ROOT/'support/processor-input-profiles.json', ROOT/'tools/unit_profiles.py', ROOT/'support/unit-profiles.json', ROOT/'tools/argument_inputs.py', ROOT/'support/argument-input-profiles.json'):
        result[source.relative_to(ROOT).as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
    return result


def execute(backend, device, evidence, nodes, collect_only=False, default_device=False, seed=0,
            allow_network_assets=False, asset_manifest=None, profile=None, argument_state=None,
            working_directory_inputs=None, sealed_input_manifest=None, test_frames_only=False, lifecycle_only=False):
    if argument_state is not None:
        argument_state = str(Path(argument_state).resolve())
    path = Path(evidence).resolve()
    if path.exists() or path == ROOT or ROOT in path.parents:
        raise ValueError('Evidence must be a new external file')
    record = {'kind': 'official-tests', 'exit_code': 1, 'collected': [], 'reports': [], 'collection_errors': []}
    if collect_only:
        record['kind'] = 'official-collection'
    record.update(backend=backend, device=device, requested_unit_profile=profile,
                  requested_argument_state=argument_state,
                  seed=seed, default_device_scope=bool(default_device),
                  selected_nodes=nodes, interpreter=sys.executable, pid=os.getpid())
    if test_frames_only or lifecycle_only:
        from unit_evidence import LIFECYCLE_SCOPE, TEST_FRAME_SCOPE
        record['tensor_trace_scope'] = LIFECYCLE_SCOPE if lifecycle_only else TEST_FRAME_SCOPE
    record['execution_configuration'] = {name:os.environ.get(name) for name in
        ('DISABLE_MULTIPROCESSING','JT_BACKEND','use_parallel_op_compiler','ASCEND_RT_VISIBLE_DEVICES',
         'JT_NO_SIGNAL_HANDLER','PYTHONFAULTHANDLER')}
    record['file_collection'] = {node.split('::', 1)[0]:{'collection_outcome':'not_completed', 'collected_nodes':0,
        'execution':'not_executed'} for node in nodes}
    record['selected_file_count'] = len(record['file_collection'])
    tracer = None
    identity = None
    previous_flags = {name:os.environ.get(name) for name in asset_access.OFFLINE_FLAGS}
    os.environ.update(asset_access.offline_environment(allow_network_assets))
    try:
        from unit_profiles import resolve
        _, binding = resolve(json.loads((ROOT/'compatibility.json').read_text()), profile, nodes, backend=backend)
        record['unit_profile'] = binding
        record['unit_profile_after'] = binding
        record['execution_configuration']['unit_profile'] = binding
        if argument_state is not None:
            if collect_only:
                raise ValueError('Argument state is for original constructor execution, not collection')
            inputs = argument_inputs.capture(argument_state,backend,device,nodes,binding,default_device)
            record['argument_state_before'] = argument_inputs.verify_materialized(Path.cwd(),inputs)
            record['execution_configuration']['argument_state_input'] = record['argument_state_before']
        record['asset_access_policy_before'] = asset_access.policy(
            allow_network_assets,asset_manifest,sealed_input_manifest=sealed_input_manifest)
        record['execution_configuration']['asset_access_policy'] = record['asset_access_policy_before']
        if allow_network_assets:
            record['network_assets_before'] = asset_access.snapshot(asset_manifest)
            if not record['network_assets_before']['verified']:
                raise ValueError('External input manifest failed before execution')
        if sealed_input_manifest is not None:
            record['sealed_inputs_before'] = asset_access.snapshot(sealed_input_manifest)
            if not record['sealed_inputs_before']['verified']:
                raise ValueError('Offline sealed input manifest failed before execution')
        if working_directory_inputs is not None:
            if allow_network_assets:
                actual = asset_access.working_directory_inventory(
                    Path.cwd(),record['network_assets_before'],expected=working_directory_inputs)
            elif sealed_input_manifest is not None:
                actual = asset_access.model_working_directory_inventory(
                    Path.cwd(),record['sealed_inputs_before'],expected=working_directory_inputs)
            else:
                raise ValueError('External test working directory requires a live or sealed input manifest')
            record['working_directory'] = dict(actual,before=actual,after=None)
        from runtime_context import runtime
        from device_runtime import tensor_device
        from unit_evidence import NodeEvidence
        import random
        import numpy as np
        import pytest
        lock = check()
        record['upstream_commit'] = lock['commit']
        record['test_asset_sources_before'] = verify_materialized_assets(Path.cwd(),nodes)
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
        identity = {}
        runtime_args = {'profile':profile, 'selected_nodes':nodes} if profile is not None else {}
        with runtime(backend, device, LIBRARY, lock['version'], identity, **runtime_args) as (active_torch, jt, identity):
            record.update(identity)
            scope_options = ({'lifecycle_only': True} if lifecycle_only else
                             {'test_frames_only': True} if test_frames_only else {})
            tracer = NodeEvidence(active_torch, jt, device, Path(evidence).with_suffix('.traces'), Path.cwd()/'tests',
                                  **scope_options)
            previous_device = active_torch.get_default_device() if default_device else None
            if default_device:
                active_torch.set_default_device(tensor_device(device))
            arguments = ['-c', str(Path.cwd() / 'pytest.ini'), '--confcutdir', str(Path.cwd()),
                         '--import-mode=importlib', '-p', 'no:cacheprovider', '-q', '-ra', '--continue-on-collection-errors']
            if collect_only:
                arguments.append('--collect-only')
            try:
                status = int(pytest.main(arguments + nodes, plugins=[Evidence()]))
                record['pytest_exit_code'] = status
            finally:
                if default_device:
                    active_torch.set_default_device(previous_device)
            record['node_placement'] = tracer.placements
            record['placement_scope'] = 'Observed test tensors only; empty, unmaterialized and unbound worker traces cannot grant device support.'
            if not record['collected'] or (not collect_only and not has_real_pass(record['reports'])):
                status = status or 5
        record.update(identity)
        record['exit_code'] = status
        return status
    finally:
        error = sys.exc_info()[1]
        asset_error = None
        if identity is not None:
            record.update(identity)
        if error:
            record.update(error=str(error), error_type=type(error).__name__, exit_code=1)
        if tracer is not None:
            record['node_placement'] = tracer.placements
        if argument_state is not None:
            try:
                inputs = argument_inputs.capture(argument_state,backend,device,nodes,
                                                record.get('unit_profile'),default_device)
                record['argument_state_after'] = argument_inputs.verify_materialized(Path.cwd(),inputs)
                if record['argument_state_before'] != record['argument_state_after']:
                    raise ValueError('Original argument input changed during execution')
            except Exception as failure:
                asset_error = failure
                record.setdefault('argument_state_errors',[]).append({'error_type':type(failure).__name__,'error':str(failure)})
                record['exit_code'] = 1
                if error is None:
                    record.update(error=str(failure),error_type=type(failure).__name__)
        try:
            record['asset_access_policy_after'] = asset_access.policy(
                allow_network_assets,asset_manifest,sealed_input_manifest=sealed_input_manifest)
            if allow_network_assets:
                record['network_assets_after'] = asset_access.snapshot(asset_manifest,record.get('network_assets_before'))
            if sealed_input_manifest is not None:
                record['sealed_inputs_after'] = asset_access.snapshot(
                    sealed_input_manifest,record.get('sealed_inputs_before'))
            if working_directory_inputs is not None:
                try:
                    if allow_network_assets:
                        actual = asset_access.working_directory_inventory(
                            Path.cwd(),record.get('network_assets_after',{}),expected=working_directory_inputs)
                    else:
                        actual = asset_access.model_working_directory_inventory(
                            Path.cwd(),record.get('sealed_inputs_after',{}),expected=working_directory_inputs)
                    record['working_directory']['after'] = actual
                    if record['working_directory']['before'] != actual:
                        raise ValueError('External test working-directory input changed during execution')
                except Exception as failure:
                    asset_error = failure
                    record.setdefault('working_directory_errors',[]).append(
                        {'error_type':type(failure).__name__,'error':str(failure)})
                    record['exit_code'] = 1
                    if error is None:
                        record.update(error=str(failure),error_type=type(failure).__name__)
            if not asset_access.receipt_valid(record,record.get('asset_access_policy_before')):
                raise ValueError('Input access policy or asset identity changed during execution')
        except Exception as failure:
            asset_error = failure
            record.setdefault('network_asset_errors',[]).append({'error_type':type(failure).__name__,'error':str(failure)})
            record['exit_code'] = 1
            if error is None:
                record.update(error=str(failure),error_type=type(failure).__name__)
        finally:
            for name,value in previous_flags.items():
                if value is None:
                    os.environ.pop(name,None)
                else:
                    os.environ[name] = value
        try:
            record['test_asset_sources_after'] = verify_materialized_assets(
                Path.cwd(),nodes,expected=record.get('test_asset_sources_before'))
        except Exception as failure:
            asset_error = failure
            record.setdefault('test_asset_errors',[]).append({'error_type':type(failure).__name__,'error':str(failure)})
            record['exit_code'] = 1
            if error is None:
                record.update(error=str(failure),error_type=type(failure).__name__)
        record['measurement_source_sha256'] = {}
        binding = record.get('unit_profile')
        try:
            record['measurement_source_sha256'] = measurement_sources(binding)
        except Exception as failure:
            asset_error = asset_error or failure
            record.setdefault('measurement_source_errors', []).append({'error_type':type(failure).__name__, 'error':str(failure)})
            record['exit_code'] = 1
            if error is None and not record.get('error'):
                record.update(error=str(failure), error_type=type(failure).__name__)
        try:
            sources=check_sources()['source_sha256']
            if record.get('test_asset_sources_after',{}).get('source_sha256',sources) != sources:
                raise ValueError('Test asset sources changed during final measurement')
            record['measurement_source_sha256'].update(sources)
        except Exception as failure:
            asset_error = asset_error or failure
            record.setdefault('test_asset_errors',[]).append({'error_type':type(failure).__name__,'error':str(failure)})
            record['exit_code'] = 1
            if error is None:
                record.update(error=str(failure),error_type=type(failure).__name__)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(record, f, indent=2)
            f.write('\n')
        if asset_error is not None and error is None:
            raise asset_error

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['jittor', 'torch'], required=True)
    p.add_argument('--device', choices=['cpu', 'cuda', 'ascend'], default='cpu')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--suite', choices=list(json.loads((ROOT / 'support/upstream-suites.json').read_text())['suites']))
    group.add_argument('--node', action='append', help='Official relative file or pytest node id; repeatable')
    group.add_argument('--all-official-tests', action='store_true', help='All pinned official test files; never a selected-suite substitute')
    p.add_argument('--profile', help='Reviewed companion profile; complete allowed files only')
    p.add_argument('--collect-only', action='store_true', help='Record collection without claiming test execution')
    p.add_argument('--default-device', action='store_true', help='Explicitly configure Torch default factories on the target device; explicit CPU inputs remain CPU')
    p.add_argument('--seed', type=seed_value, default=0)
    p.add_argument('--timeout', type=int, default=1800, help='Worker wall-clock limit in seconds; timeout remains failure evidence')
    trace = p.add_mutually_exclusive_group()
    trace.add_argument('--test-frame-trace', action='store_true',
                       help='Trace tensor observations in the original test frames only, with no device qualification')
    trace.add_argument('--lifecycle-trace', action='store_true',
                       help='Record pytest and process lifecycle evidence with no tensor profiling or device qualification')
    p.add_argument('--allow-network-assets', action='store_true', help='Explicitly permit live SDK Hub metadata and input downloads; requires an external manifest')
    p.add_argument('--asset-manifest', type=Path, help='External schema1 cache/input identity manifest required in network mode')
    p.add_argument('--sealed-input-manifest', type=Path,
                   help='External schema1 model snapshots or verified local aliases for offline literal-ID inputs')
    p.add_argument('--working-directory', type=Path,
                   help='Use an existing external directory bound either as a live manifest cache root or as the exact original-ID copies in an offline sealed model manifest')
    p.add_argument('--argument-state', type=Path, help='Reviewed genuine SDK argument-only state for the complete Native Megatron smoke file; contains no weights')
    p.add_argument('--output', type=Path, required=True, help='New external evidence JSON; never overwritten')
    args = p.parse_args()
    if args.timeout <= 0:
        p.error('--timeout must be positive')
    if bool(args.allow_network_assets) != bool(args.asset_manifest):
        p.error('--allow-network-assets and --asset-manifest must be used together')
    if args.sealed_input_manifest is not None and (args.allow_network_assets or args.asset_manifest):
        p.error('--sealed-input-manifest is offline-only and cannot be combined with live asset access')
    if args.sealed_input_manifest is not None and args.working_directory is None:
        p.error('--sealed-input-manifest requires --working-directory with original model-ID directories')
    if args.argument_state is not None and args.collect_only:
        p.error('--argument-state requires original constructor execution, not collection')
    nodes = selection(args.suite, args.node, args.all_official_tests)
    if args.output.exists() or ROOT == args.output.resolve() or ROOT in args.output.resolve().parents:
        p.error('Output must be a new file outside the repository')
    worker_output = args.output.resolve().with_suffix('.worker.json')
    if worker_output.exists():
        p.error('Worker receipt already exists; choose a new output prefix')
    retained_outputs = args.output.resolve().with_suffix('.outputs')
    if generated_outputs.expected_outputs(nodes) and retained_outputs.exists():
        p.error('Generated diagnostic directory already exists; choose a new output prefix')
    if args.suite:
        suite = json.loads((ROOT / 'support/upstream-suites.json').read_text())['suites'][args.suite]
        if args.device != suite['device']:
            p.error('Selected suite requires its declared device; use explicit --node for another reviewed placement')
    env = os.environ.copy()
    for key in ('PYTEST_ADDOPTS', 'PYTEST_PLUGINS'):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    env.update(asset_access.offline_environment(args.allow_network_assets))
    env['PYTHONHASHSEED'] = str(args.seed)
    if args.backend == 'jittor' and args.device == 'ascend':
        # The single-process trace contract cannot cover an idle compiler pool.
        # This documented Jittor build mode runs compilation in the owner process;
        # tests that create real workers remain visible to the observer.
        env.update(DISABLE_MULTIPROCESSING='1',use_parallel_op_compiler='0',
                   JT_NO_SIGNAL_HANDLER='1',PYTHONFAULTHANDLER='1')
    code, launch_error, launch_error_type = 1, None, None
    launch = None
    materialization = {}
    input_assets = {}
    sealed_assets = {}
    launcher_working_directory = None
    expected_policy = None
    expected_profile = None
    argument_state = {}
    expected_argument = None
    output_retention = None
    try:
        from unit_profiles import resolve
        if args.profile is not None and (args.suite or args.all_official_tests):
            raise ValueError('Unit profile requires explicit complete file selection')
        _, expected_profile = resolve(json.loads((ROOT/'compatibility.json').read_text()), args.profile, nodes, backend=args.backend)
        if args.argument_state is not None:
            expected_argument = argument_inputs.capture(args.argument_state,args.backend,args.device,
                                                       nodes,expected_profile,args.default_device)
        expected_policy = asset_access.policy(args.allow_network_assets,args.asset_manifest,env,
                                              sealed_input_manifest=args.sealed_input_manifest)
        if args.allow_network_assets:
            input_assets['before'] = asset_access.snapshot(args.asset_manifest)
            if not input_assets['before']['verified']:
                raise ValueError('External input manifest failed before worker launch')
        if args.sealed_input_manifest is not None:
            sealed_assets['before'] = asset_access.snapshot(args.sealed_input_manifest)
            if not sealed_assets['before']['verified']:
                raise ValueError('Offline sealed input manifest failed before worker launch')
        working_directory_inputs = None
        if args.working_directory is not None:
            if args.allow_network_assets:
                working_directory_inputs = asset_access.working_directory_inventory(
                    args.working_directory,input_assets['before'])
            elif args.sealed_input_manifest is not None:
                working_directory_inputs = asset_access.model_working_directory_inventory(
                    args.working_directory,sealed_assets['before'])
            else:
                raise ValueError('--working-directory requires --allow-network-assets and --asset-manifest, or --sealed-input-manifest')
            launcher_working_directory = dict(working_directory_inputs,
                before=working_directory_inputs,after=None)
            directory_context = nullcontext(working_directory_inputs['path'])
        else:
            directory_context = tempfile.TemporaryDirectory(prefix='swift-official-')
        with directory_context as directory:
            work = Path(directory)
            materialization['before'] = materialize_tests(
                work,nodes,existing_inputs=working_directory_inputs['files'] if working_directory_inputs else None)
            if expected_argument is not None:
                argument_state['before'] = argument_inputs.materialize(work,expected_argument)
            env['PYTHONPATH'] = os.pathsep.join(filter(None,[env.get('PYTHONPATH'),str(ROOT/'tools'),str(work)]))
            worker = 'from run_upstream_tests import execute; import sys,json; raise SystemExit(execute(*json.loads(sys.argv[1])))'
            options = [args.backend, args.device, str(worker_output), nodes, args.collect_only, args.default_device, args.seed,
                       args.allow_network_assets,str(args.asset_manifest.resolve()) if args.asset_manifest else None]
            options.extend([args.profile, str(args.argument_state.resolve()) if args.argument_state else None,
                            working_directory_inputs, str(args.sealed_input_manifest.resolve()) if args.sealed_input_manifest else None,
                            args.test_frame_trace])
            if args.lifecycle_trace:
                options.append(True)
            try:
                launch = run_worker([sys.executable,'-u','-c',worker,json.dumps(options)],
                                    env=env,cwd=work,timeout=args.timeout)
            finally:
                output_retention = generated_outputs.capture(work,retained_outputs,nodes)
            code, launch_error, launch_error_type = launch['returncode'], launch['error'], launch['error_type']
            materialization['after'] = verify_materialized_assets(work,nodes,expected=materialization['before'])
            if working_directory_inputs is not None:
                if args.allow_network_assets:
                    after_snapshot = input_assets.get('after') or asset_access.snapshot(args.asset_manifest,input_assets.get('before'))
                    after_inputs = asset_access.working_directory_inventory(
                        work,after_snapshot,expected=working_directory_inputs)
                else:
                    sealed_assets['after'] = asset_access.snapshot(
                        args.sealed_input_manifest,sealed_assets.get('before'))
                    after_inputs = asset_access.model_working_directory_inventory(
                        work,sealed_assets['after'],expected=working_directory_inputs)
                launcher_working_directory['after'] = after_inputs
                if launcher_working_directory['before'] != launcher_working_directory['after']:
                    raise ValueError('External test working-directory input changed during execution')
            if expected_argument is not None:
                current = argument_inputs.capture(args.argument_state,args.backend,args.device,
                                                  nodes,expected_profile,args.default_device)
                argument_state['after'] = argument_inputs.verify_materialized(work,current)
                if argument_state['after'] != argument_state['before']:
                    raise ValueError('Argument state changed between parent preparation and closure')
    except subprocess.TimeoutExpired:
        code, launch_error_type = 124, 'TimeoutExpired'
        launch_error = 'Official test worker exceeded its declared wall-clock limit'
    except KeyboardInterrupt:
        code, launch_error_type, launch_error = 130, 'KeyboardInterrupt', 'Official test launcher interrupted'
    except Exception as error:
        code, launch_error_type, launch_error = code or 1, type(error).__name__, str(error)
    finally:
        if args.allow_network_assets:
            input_assets['after'] = asset_access.snapshot(args.asset_manifest,input_assets.get('before'))
            if not input_assets['after']['verified']:
                code = code or 1
                launch_error_type = launch_error_type or 'ValueError'
                launch_error = launch_error or 'External input manifest failed after worker execution'
        if args.sealed_input_manifest is not None and 'after' not in sealed_assets:
            sealed_assets['after'] = asset_access.snapshot(
                args.sealed_input_manifest,sealed_assets.get('before'))
    record = {'kind':'official-collection' if args.collect_only else 'official-tests',
              'backend':args.backend,'device':args.device,'requested_unit_profile':args.profile,'collected':[],'reports':[],
              'requested_argument_state':str(args.argument_state.resolve()) if args.argument_state else None,
              'collection_errors':[],'selected_nodes':nodes,'exit_code':code or 1}
    record['file_collection'] = {node.split('::',1)[0]:{'collection_outcome':'not_completed',
        'collected_nodes':0,'execution':'not_executed'} for node in nodes}
    record['selected_file_count'] = len(record['file_collection'])
    if worker_output.is_file():
        payload = None
        try:
            payload = worker_output.read_bytes()
            child = json.loads(payload.decode('utf-8'))
            if not isinstance(child,dict):
                raise ValueError('Worker receipt must be an object')
            record.update(child)
            record['worker_reported_exit_code'] = child.get('exit_code')
            record['exit_code'] = code or (child.get('exit_code') if type(child.get('exit_code')) is int else 1)
            if child.get('exit_code') == 0:
                from runtime_context import installation_receipt_valid
                from unit_profiles import verify_record
                if not installation_receipt_valid(child):
                    code = code or 1
                    record.update(exit_code=code, worker_receipt_error=
                                  'Successful worker receipt contradicts installation identity evidence')
                else:
                    verify_record(child,expected_profile)
                if not asset_access.receipt_valid(child,expected_policy,input_assets.get('before'),input_assets.get('after'),
                        sealed_assets.get('before'),sealed_assets.get('after')):
                    code = code or 1
                    record['exit_code'] = code
                    record.setdefault('worker_receipt_error',
                                      'Successful worker receipt contradicts input access policy evidence')
                try:
                    child['launcher_argument_state'] = argument_state
                    argument_inputs.verify_record(child,argument_state.get('before'))
                except (ValueError,OSError,KeyError,TypeError) as error:
                    code = code or 1
                    record.update(exit_code=code,worker_receipt_error=str(error))
        except (ValueError, OSError) as error:
            code = code or 1
            record.update(exit_code=code,worker_receipt_error=str(error))
        record['worker_receipt'] = {'path':str(worker_output),
            'sha256':hashlib.sha256(payload).hexdigest() if payload is not None else None}
    else:
        record['missing_worker_receipt'] = True
    record['launcher_unit_profile'] = expected_profile
    record['launcher_exit_code'] = code
    record['launcher_asset_access_policy'] = expected_policy
    record['launcher_network_assets'] = input_assets
    if args.sealed_input_manifest is not None:
        record['launcher_sealed_inputs'] = sealed_assets
    if launcher_working_directory is not None:
        record['launcher_working_directory'] = launcher_working_directory
    record['test_materialization'] = materialization
    record['launcher_argument_state'] = argument_state
    record['generated_outputs'] = output_retention
    if launch is not None:
        record['worker_process_exit_code'] = launch['worker_process_exit_code']
        record['process_control'] = launch['process_control']
    if launch_error:
        record['launcher_error'] = launch_error
        record['launcher_error_type'] = launch_error_type
    if launcher_working_directory is not None and record.get('worker_receipt'):
        try:
            record['audited_working_directory'] = asset_access.verify_working_directory_record(record)
        except (ValueError,OSError,KeyError,TypeError) as failure:
            code = code or 1
            record['exit_code'] = code
            record['worker_receipt_error'] = str(failure)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(record,stream,indent=2)
        stream.write('\n')
    return record['exit_code']
if __name__ == '__main__':
    raise SystemExit(main())
