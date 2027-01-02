"""Prepare the official test tree and invoke the existing owned worker process."""
from contextlib import nullcontext
from dataclasses import dataclass, field
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import argument_inputs
import asset_access
import generated_outputs
from test_materializer import materialize_tests
from upstream_inventory import ROOT
from upstream_receipts import interactive_input


def worker_environment(args):
    env = os.environ.copy()
    for key in ('PYTEST_ADDOPTS', 'PYTEST_PLUGINS'):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHONHASHSEED=str(args.seed))
    env.update(asset_access.offline_environment(args.allow_network_assets))
    if args.backend == 'jittor' and args.device == 'ascend':
        # Keep compilation in the owner. Genuine test workers remain visible to the observer.
        env.update(DISABLE_MULTIPROCESSING='1', use_parallel_op_compiler='0',
                   JT_NO_SIGNAL_HANDLER='1', PYTHONFAULTHANDLER='1')
    return env


def _absolute(path):
    return str(path.resolve()) if path else None


def worker_command(args, worker_output, nodes, inputs, stdin_input=None):
    # Retain both prior positional forms when no transcript is requested.
    options = [
        args.backend, args.device, str(worker_output), nodes, args.collect_only, args.default_device,
        args.seed, args.allow_network_assets, _absolute(args.asset_manifest), args.profile,
        _absolute(args.argument_state), inputs, _absolute(args.sealed_input_manifest), args.test_frame_trace,
    ]
    if args.lifecycle_trace or stdin_input is not None:
        options.append(args.lifecycle_trace)
    if stdin_input is not None:
        options.append(stdin_input)
    entry = ('import sys, json; sys.path.insert(0, ' + repr(str(ROOT / 'tools')) + '); '
             'from run_upstream_tests import execute; raise SystemExit(execute(*json.loads(sys.argv[1])))')
    return [sys.executable, '-u', '-c', entry, json.dumps(options)]


@dataclass
class Launch:
    """Partial observations survive setup, subprocess and teardown failures."""
    args: argparse.Namespace
    nodes: list
    worker_output: Path
    retained_outputs: Path
    code: int = 1
    error: str | None = None
    error_type: str | None = None
    process: dict | None = None
    profile: dict | None = None
    policy: dict | None = None
    working_directory: dict | None = None
    outputs: dict | None = None
    retention_error: dict | None = None
    materialization: dict = field(default_factory=dict)
    arguments: dict = field(default_factory=dict)
    network: dict = field(default_factory=dict)
    sealed: dict = field(default_factory=dict)
    stdin_input: dict | None = None

    def _argument_input(self):
        args = self.args
        return argument_inputs.capture(args.argument_state, args.backend, args.device,
                                       self.nodes, self.profile, args.default_device)

    def _prepare(self, env):
        from unit_profiles import resolve

        args = self.args
        if args.stdin_file is not None:
            self.stdin_input, _ = interactive_input(args.stdin_file)
        if args.profile is not None and (args.suite or args.all_official_tests):
            raise ValueError('Unit profile requires explicit complete file selection')
        config = json.loads((ROOT / 'compatibility.json').read_bytes())
        _, self.profile = resolve(config, args.profile, self.nodes, backend=args.backend)
        expected = self._argument_input() if args.argument_state is not None else None
        self.policy = asset_access.policy(args.allow_network_assets, args.asset_manifest, env,
                                          sealed_input_manifest=args.sealed_input_manifest)
        if args.allow_network_assets:
            self.network['before'] = asset_access.snapshot(args.asset_manifest)
            if not self.network['before']['verified']:
                raise ValueError('External input manifest failed before worker launch')
        if args.sealed_input_manifest is not None:
            self.sealed['before'] = asset_access.snapshot(args.sealed_input_manifest)
            if not self.sealed['before']['verified']:
                raise ValueError('Offline sealed input manifest failed before worker launch')
        if args.working_directory is not None:
            before = self._inventory(args.working_directory, 'before')
            self.working_directory = dict(before, before=before, after=None)
        return expected

    def _inventory(self, work, phase):
        expected = self.working_directory['before'] if self.working_directory else None
        if self.args.allow_network_assets:
            return asset_access.working_directory_inventory(work, self.network[phase], expected=expected)
        if self.args.sealed_input_manifest is not None:
            return asset_access.model_working_directory_inventory(work, self.sealed[phase], expected=expected)
        raise ValueError('--working-directory requires --allow-network-assets and --asset-manifest, or --sealed-input-manifest')

    def _observe_inputs_after(self):
        if self.args.allow_network_assets:
            self.network['after'] = asset_access.snapshot(self.args.asset_manifest, self.network.get('before'))
        if self.args.sealed_input_manifest is not None and 'after' not in self.sealed:
            self.sealed['after'] = asset_access.snapshot(self.args.sealed_input_manifest, self.sealed.get('before'))

    def _close_inputs(self, work, verify_assets):
        self.materialization['after'] = verify_assets(work, self.nodes, expected=self.materialization['before'])
        if self.working_directory is not None:
            self._observe_inputs_after()
            after = self._inventory(work, 'after')
            self.working_directory['after'] = after
            if self.working_directory['before'] != after:
                raise ValueError('External test working-directory input changed during execution')
        if 'before' in self.arguments:
            self.arguments['after'] = argument_inputs.verify_materialized(work, self._argument_input())
            if self.arguments['after'] != self.arguments['before']:
                raise ValueError('Argument state changed between parent preparation and closure')

    def _run(self, work, env, inputs, run_worker):
        # Spawned children need the same tools and materialized tests as their parent.
        paths = [str(ROOT / 'tools'), env.get('PYTHONPATH'), str(work)]
        env['PYTHONPATH'] = os.pathsep.join(filter(None, paths))
        command = worker_command(self.args, self.worker_output, self.nodes, inputs, self.stdin_input)
        completed = False
        try:
            self.process = run_worker(command, env=env, cwd=work, timeout=self.args.timeout)
            self.code = self.process['returncode']
            self.error = self.process['error']
            self.error_type = self.process['error_type']
            control = self.process['process_control']
            if self.code == 0 and (self.error or control.get('closed') is not True or control.get('remaining_pids')
                                   or control.get('cleanup_errors') or self.process['worker_process_exit_code'] != 0):
                raise ValueError('Worker process completion or ownership is inconsistent')
            completed = True
        finally:
            try:
                self.outputs = generated_outputs.capture(work, self.retained_outputs, self.nodes)
            except Exception as failure:
                self.retention_error = {'error_type': type(failure).__name__, 'error': str(failure)}
                if completed and not self.error:
                    raise

    def perform(self, run_worker, verify_assets):
        env = worker_environment(self.args)
        try:
            expected = self._prepare(env)
            inputs = self.working_directory['before'] if self.working_directory else None
            directory = (nullcontext(inputs['path']) if inputs is not None
                         else tempfile.TemporaryDirectory(prefix='swift-official-'))
            with directory as path:
                work = Path(path)
                self.materialization['before'] = materialize_tests(
                    work, self.nodes, existing_inputs=inputs['files'] if inputs is not None else None)
                if expected is not None:
                    self.arguments['before'] = argument_inputs.materialize(work, expected)
                self._run(work, env, inputs, run_worker)
                self._close_inputs(work, verify_assets)
        except subprocess.TimeoutExpired:
            self.code, self.error_type = 124, 'TimeoutExpired'
            self.error = 'Official test worker exceeded its declared wall-clock limit'
        except KeyboardInterrupt:
            self.code, self.error_type, self.error = 130, 'KeyboardInterrupt', 'Official test launcher interrupted'
        except Exception as error:
            self.code = self.code or 1
            if not self.error:
                self.error_type, self.error = type(error).__name__, str(error)
        finally:
            self._observe_inputs_after()
            if self.sealed and not self.sealed['after']['verified']:
                self.code = self.code or 1
                self.error_type = self.error_type or 'ValueError'
                self.error = self.error or 'Offline sealed input manifest failed after worker execution'
            if self.network and not self.network['after']['verified']:
                self.code = self.code or 1
                self.error_type = self.error_type or 'ValueError'
                self.error = self.error or 'External input manifest failed after worker execution'
