"""Task-local runtime guard for the public `swift infer` console route."""
import os
import sys


def _public_infer_entry(argv):
    entry = str(argv[0]).replace('\\', '/') if argv else ''
    return entry.endswith('/bin/swift') or entry.endswith('/swift/cli/infer.py')


_is_public_entry = _public_infer_entry(sys.argv)
if (os.environ.get('SWIFT_INFER_CLI_GUARD') == '1'
        and os.environ.get('SWIFT_INFER_CLI_BOOTSTRAP_ONLY') != '1'
        and not _is_public_entry):
    # Cold Jittor import launches Python helpers (including ``python -c``)
    # while the importing CLI process owns jittor.lock. Importing Jittor again
    # from a helper's sitecustomize makes that helper wait on its own parent.
    # Only record the helper route using the standard library.
    import json as _helper_json
    _helper_trace = os.path.join(os.environ['SWIFT_INFER_CLI_RUN_DIR'],
                                 'sitecustomize-process-trace.jsonl')
    os.makedirs(os.path.dirname(_helper_trace), exist_ok=True)
    with open(_helper_trace, 'a', encoding='utf-8') as _stream:
        _stream.write(_helper_json.dumps({'phase': 'helper-sitecustomize-skipped',
                                          'pid': os.getpid(), 'ppid': os.getppid(),
                                          'argv': sys.argv, 'executable': sys.executable}) + '\n')

if os.environ.get('SWIFT_INFER_CLI_BOOTSTRAP_ONLY') == '1':
    # A stdlib-only path used by the no-GPU smoke to execute this exact module
    # after interpreter sitecustomize resolution.
    import json as _bootstrap_json
    from infer_cli_child_bootstrap import chain_jittor_shim_sitecustomize as _chain_shim
    _bootstrap_trace_path = os.path.join(os.environ['SWIFT_INFER_CLI_RUN_DIR'], 'bootstrap-trace.jsonl')
    def _bootstrap_trace(phase, **fields):
        with open(_bootstrap_trace_path, 'a', encoding='utf-8') as _stream:
            _stream.write(_bootstrap_json.dumps({'phase': phase, 'pid': os.getpid(), **fields}) + '\n')
            _stream.flush()
            os.fsync(_stream.fileno())
    _bootstrap_trace('task-sitecustomize-enter', resolved=__file__)
    _chain_shim(sys.path, __file__, trace=_bootstrap_trace)

if (os.environ.get('SWIFT_INFER_CLI_GUARD') == '1'
        and os.environ.get('SWIFT_INFER_CLI_BOOTSTRAP_ONLY') != '1'
        and _is_public_entry):
    import hashlib
    import importlib
    import importlib.metadata as metadata
    import json
    import tempfile
    from collections import Counter

    _trace_path = os.path.join(os.environ['SWIFT_INFER_CLI_RUN_DIR'], 'sitecustomize-process-trace.jsonl')

    def _trace(phase, **fields):
        row = {
            'phase': phase, 'pid': os.getpid(), 'ppid': os.getppid(),
            'argv': sys.argv, 'executable': sys.executable,
            'guard_env': os.environ.get('SWIFT_INFER_CLI_GUARD'),
            'pythonpath_has_source': any(
                os.path.realpath(p or os.getcwd()) == os.path.realpath(os.path.dirname(__file__))
                for p in sys.path),
            **fields,
        }
        os.makedirs(os.path.dirname(_trace_path), exist_ok=True)
        with open(_trace_path, 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
            stream.flush()
            os.fsync(stream.fileno())

    _trace('sitecustomize-enter')

    from infer_cli_child_bootstrap import install_infer_child_bootstrap
    from infer_cli_child_bootstrap import chain_jittor_shim_sitecustomize
    # The shim sitecustomize normally wins in child interpreters and performs
    # quiet-mode, sys.path, and stdlib-dataclasses repairs. The child wrapper
    # makes this task guard win, so explicitly chain those same repairs first.
    chain_jittor_shim_sitecustomize(sys.path, __file__, trace=_trace)
    install_infer_child_bootstrap(os.path.dirname(__file__), trace=_trace)
    import re
    from pathlib import Path
    import jittor as jt
    import swift.pipelines as pipelines
    infer_module = importlib.import_module('swift.pipelines.infer.infer')
    _state = {}
    _original_init = infer_module.SwiftInfer.__init__
    _original_main = infer_module.SwiftInfer.main
    _original_infer_main = infer_module.infer_main

    def _write_report(payload):
        target = Path(os.environ['SWIFT_INFER_CLI_RUNTIME_JSON'])
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix='.runtime-', dir=target.parent, text=True)
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, default=str)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, target)

    def _capture_init(self, *args, **kwargs):
        _trace('swiftinfer-init-enter', class_module=type(self).__module__)
        if _state.get('infer_main_active'):
            _original_init(self, *args, **kwargs)
        else:
            _state.setdefault('fallback_before', int(jt.core.backend_fallback_count()))
            with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
                _original_init(self, *args, **kwargs)
        _state['pipeline'] = self

    infer_module.SwiftInfer.__init__ = _capture_init

    def _distribution(name):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            return None
        direct = dist.read_text('direct_url.json')
        return {'version': dist.version, 'direct_url': json.loads(direct) if direct else None}

    def _revision(distributions, name):
        direct = distributions[name]['direct_url']
        if not direct:
            return None
        vcs = direct.get('vcs_info') or {}
        if vcs.get('commit_id'):
            return vcs['commit_id']
        match = re.search(r'([0-9a-f]{40})(?:$|[^0-9a-f])', direct.get('url', ''))
        return match.group(1) if match else None

    def _record_runtime(pipeline, result, before, entrypoint_hook):
        report = {
            'status': 'running', 'backend_policy': 'jittor.runtime.scope(use_cuda=1, backend_fallback=error)',
            'entrypoint_hook': entrypoint_hook, 'entrypoint_pid': os.getpid(),
            'entrypoint_argv': sys.argv,
            'python': sys.version, 'python_executable': sys.executable,
            'slurm_job_id': os.getenv('SLURM_JOB_ID'), 'slurm_step_id': os.getenv('SLURM_STEP_ID'),
            'node': os.getenv('SLURMD_NODENAME') or os.getenv('HOSTNAME'),
            'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES'),
            'distributions': {name: _distribution(name) for name in
                              ('ms-swift', 'jittor', 'jittor-compat', 'jittor-torch', 'transformers', 'peft')},
            'torch_shim_path': None, 'jittor_core_binary': None,
        }
        report['fallback_before'] = before
        core_path = Path(jt.core.__file__).resolve()
        engine = pipeline.infer_engine
        model = engine.model
        device_counts = Counter(str(param.device) for param in model.parameters())
        parameter_count = sum(device_counts.values())
        parameter_dtype_counts = Counter(str(param.dtype) for param in model.parameters())
        import torch
        report.update({
            'swift_version': getattr(__import__('swift'), '__version__', None),
            'engine': f'{type(engine).__module__}.{type(engine).__name__}',
            'model_class': f'{type(model).__module__}.{type(model).__name__}',
            'model_path': str(pipeline.args.model),
            'infer_backend': pipeline.args.infer_backend,
            'torch_shim_path': str(Path(torch.__file__).resolve()),
            'use_cuda': int(jt.flags.use_cuda),
            'hardware': torch.cuda.get_device_name(0),
            'model_parameter_count': parameter_count,
            'parameter_devices': dict(device_counts),
            'parameter_dtypes': dict(parameter_dtype_counts),
            'jittor_core_binary': {
                'path': str(core_path), 'bytes': core_path.stat().st_size,
                'sha256': hashlib.sha256(core_path.read_bytes()).hexdigest(),
            } if core_path.is_file() else None,
        })
        after = int(jt.core.backend_fallback_count())
        report['fallback_after'] = after
        report['fallback_delta'] = after - before
        expected_cache = Path(os.environ['JITTOR_HOME']).resolve()
        report['core_binary_under_task_cache'] = expected_cache in core_path.parents
        report['checks'] = {
            'use_cuda': report['use_cuda'] == 1,
            'hardware_rtx4090': '4090' in report['hardware'],
            'transformers_engine': report['engine'] == 'swift.infer_engine.transformers_engine.TransformersEngine',
            'all_model_parameters_cuda0': parameter_count > 0 and dict(device_counts) == {'cuda:0': parameter_count},
            'float32_parameters': dict(parameter_dtype_counts) == {'torch.float32': parameter_count},
            'core_binary_present_and_task_local': bool(report['jittor_core_binary']) and report['core_binary_under_task_cache'],
            'torch_shim_active': '/jittor/compat/shim/resources/torch/__init__.py' in (report['torch_shim_path'] or ''),
            'fallback_delta_zero': after == before,
            'source_commits': {
                'swift': _revision(report['distributions'], 'ms-swift'),
                'jittor': _revision(report['distributions'], 'jittor'),
                'compat': _revision(report['distributions'], 'jittor-compat'),
                'jittor_torch': _revision(report['distributions'], 'jittor-torch'),
            },
        }
        checks = report['checks']
        checks['source_commits_match'] = checks['source_commits'] == {
            'swift': 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2',
            'jittor': 'fa124604ffbca11ec2236b647d0725621d5b1298',
            'compat': 'f82913e38fbf0487e64a898449a75e1021e520c4',
            'jittor_torch': '344749b472e7a2465578e0c96fcdbce68da6f3e1',
        }
        report['result_count'] = len(result) if isinstance(result, list) else None
        report['status'] = 'passed' if all(v for k, v in checks.items() if k != 'source_commits') and checks['source_commits_match'] else 'failed'
        _write_report(report)
        if report['status'] != 'passed':
            raise RuntimeError(f'CUDA/runtime guard failed: {checks}')
        return result

    def _guarded_pipeline_main(self, *args, **kwargs):
        _trace('swiftinfer-main-enter', class_module=type(self).__module__)
        if _state.get('infer_main_active'):
            return _original_main(self, *args, **kwargs)
        before = int(jt.core.backend_fallback_count())
        try:
            with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
                result = _original_main(self, *args, **kwargs)
                jt.sync_all()
                return _record_runtime(self, result, _state.get('fallback_before', before),
                                       'SwiftInfer.main-fallback-no-infer-main-wrapper')
        except BaseException as exc:
            _write_report({'status': 'failed', 'entrypoint_hook': 'SwiftInfer.main-fallback-no-infer-main-wrapper',
                           'entrypoint_pid': os.getpid(), 'entrypoint_argv': sys.argv,
                           'error_type': type(exc).__name__, 'error': str(exc)})
            raise

    def _guarded_infer_main(args=None):
        _trace('infer-main-enter', infer_module=infer_module.__name__,
               pipeline_class=f'{infer_module.SwiftInfer.__module__}.{infer_module.SwiftInfer.__name__}')
        before = int(jt.core.backend_fallback_count())
        _state['fallback_before'] = before
        _state['infer_main_active'] = True
        try:
            with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
                result = _original_infer_main(args)
                jt.sync_all()
                return _record_runtime(_state['pipeline'], result, before,
                                       'swift.pipelines.infer_main')
        except BaseException as exc:
            _write_report({'status': 'failed', 'entrypoint_hook': 'swift.pipelines.infer_main',
                           'entrypoint_pid': os.getpid(), 'entrypoint_argv': sys.argv,
                           'fallback_after': int(jt.core.backend_fallback_count()),
                           'fallback_delta': int(jt.core.backend_fallback_count()) - before,
                           'error_type': type(exc).__name__, 'error': str(exc)})
            raise
        finally:
            _state['infer_main_active'] = False

    infer_module.infer_main = _guarded_infer_main
    pipelines.infer_main = _guarded_infer_main
    infer_module.SwiftInfer.main = _guarded_pipeline_main

    _trace('sitecustomize-hooks-installed', infer_module= infer_module.__name__,
           pipeline_attr_is_guarded=pipelines.infer_main is _guarded_infer_main,
           infer_module_attr_is_guarded=infer_module.infer_main is _guarded_infer_main,
           pipeline_main_is_guarded=infer_module.SwiftInfer.main is _guarded_pipeline_main)
