"""Task-local PYTHONPATH repair for the real `swift infer` Python child."""
from __future__ import annotations

import os
import importlib.util
import subprocess


def chain_jittor_shim_sitecustomize(search_path, own_sitecustomize, trace=None):
    """Run the shim's own startup repair after the task sitecustomize wins."""
    own = os.path.realpath(os.fspath(own_sitecustomize))
    for item in search_path:
        candidate = os.path.join(item or os.getcwd(), 'sitecustomize.py')
        if not os.path.isfile(candidate) or os.path.realpath(candidate) == own:
            continue
        try:
            with open(candidate, encoding='utf-8') as stream:
                source = stream.read()
        except OSError:
            continue
        if '_jt_drop_internal_package_paths' not in source or '_jt_preload_stdlib_dataclasses' not in source:
            continue
        candidate = os.path.realpath(candidate)
        spec = importlib.util.spec_from_file_location('_jittor_torch_child_sitecustomize', candidate)
        if spec is None or spec.loader is None:
            raise ImportError(f'cannot load shim sitecustomize: {candidate}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if trace is not None:
            trace('shim-sitecustomize-chained', path=candidate)
        return candidate
    if trace is not None:
        trace('shim-sitecustomize-not-found')
    return None


def install_infer_child_bootstrap(source_root, trace=None):
    """Make this task's sitecustomize win over the shim's child sitecustomize.

    The Jittor Torch shim prepends its own site-packages directory to
    PYTHONPATH. That directory contains a sitecustomize.py, so the task guard
    must be first when Swift launches its `swift/cli/infer.py` child.
    """
    original_run = subprocess.run
    source = os.path.realpath(os.fspath(source_root))

    def run(command, *args, **kwargs):
        if (isinstance(command, (list, tuple)) and len(command) >= 2
                and str(command[1]).replace('\\', '/').endswith('/swift/cli/infer.py')):
            child_env = dict(kwargs.get('env') or os.environ)
            paths = [item for item in child_env.get('PYTHONPATH', '').split(os.pathsep) if item]
            normalized = [os.path.realpath(item) for item in paths]
            paths = [item for item in paths if os.path.realpath(item) != source]
            child_env['PYTHONPATH'] = os.pathsep.join([source, *paths])
            kwargs['env'] = child_env
            if trace is not None:
                first_site = next((os.path.join(item, 'sitecustomize.py') for item in paths
                                   if os.path.isfile(os.path.join(item, 'sitecustomize.py'))), None)
                trace('infer-child-dispatch', child_argv=list(command),
                      child_pythonpath=child_env['PYTHONPATH'],
                      task_source_was_present=source in normalized,
                      task_source_first=child_env['PYTHONPATH'].split(os.pathsep)[0] == source,
                      previously_first_sitecustomize=first_site)
        return original_run(command, *args, **kwargs)

    subprocess.run = run
    return original_run
