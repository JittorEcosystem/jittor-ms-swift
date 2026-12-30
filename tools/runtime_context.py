"""Explicit backend identity and device scopes shared by numerical tools."""
from contextlib import contextmanager, nullcontext
from email.parser import BytesParser
import hashlib
import importlib
import importlib.metadata
from importlib.metadata import DistributionFinder, MetadataPathFinder, PathDistribution
import os
import sys
import platform
import importlib.util
import json
import re
from pathlib import Path
from device_runtime import ascend_hardware, native_extension, platform_device, tensor_device, verify_tensor
import runtime_projection


_INSTALLATION_DEPENDENCIES = (
    'torch', 'torch-npu', 'jittor', 'jittor-compat', 'modelscope', 'modelscope-hub',
    'math-verify', 'latex2sympy2-extended', 'sympy', 'antlr4-python3-runtime',
    'huggingface-hub', 'tokenizers', 'safetensors', 'transformers-stream-generator',
)
_METADATA_FILES = ('METADATA', 'PKG-INFO', 'RECORD', 'direct_url.json', 'INSTALLER',
                   'WHEEL', 'REQUESTED', 'entry_points.txt', 'top_level.txt')


def _canonical_distribution(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def _stat_identity(value):
    return tuple(getattr(value, name) for name in
                 ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns'))


def _metadata_file(path):
    """Hash a single opened file, retaining no raw direct_url or RECORD text."""
    try:
        stream = path.open('rb')
    except FileNotFoundError:
        return None, None
    digest, chunks = hashlib.sha256(), []
    with stream:
        before = os.fstat(stream.fileno())
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
            if path.name in ('METADATA', 'PKG-INFO'):
                chunks.append(chunk)
        after = os.fstat(stream.fileno())
    if _stat_identity(before) != _stat_identity(after) or _stat_identity(after) != _stat_identity(path.stat()):
        raise RuntimeError('Installation metadata changed while being read')
    return dict(path=str(path.absolute()), resolved_path=str(path.resolve(strict=True)),
                sha256=digest.hexdigest(), device=after.st_dev, inode=after.st_ino,
                size=after.st_size, mtime_ns=after.st_mtime_ns, ctime_ns=after.st_ctime_ns), b''.join(chunks)


def _directory_binding(path):
    value = path.stat()
    if not path.is_dir():
        raise RuntimeError('Installation metadata requires an actual directory')
    # Shared site-packages mtime changes when unrelated packages are installed.
    # Bind the directory itself without treating those unrelated writes as drift.
    return dict(path=str(path.absolute()), resolved_path=str(path.resolve(strict=True)),
                device=value.st_dev, inode=value.st_ino)


def _path_installation_identity(name, dist):
    directory = Path(dist._path)
    root = Path(dist.locate_file(''))
    before = (_directory_binding(directory), _directory_binding(root))
    files, metadata = {}, None
    for filename in _METADATA_FILES:
        files[filename], payload = _metadata_file(directory / filename)
        if payload is not None and metadata is None:
            metadata = BytesParser().parsebytes(payload)
    if metadata is None or _canonical_distribution(metadata.get('Name', '')) != name:
        raise RuntimeError('Missing or mismatched installation metadata')
    version = metadata.get('Version', '')
    if not re.fullmatch(r'[A-Za-z0-9.!+_-]+', version):
        raise RuntimeError('Invalid installation version metadata')
    if before != (_directory_binding(directory), _directory_binding(root)):
        raise RuntimeError('Installation root changed while being read')
    return dict(version=version, metadata_directory=before[0], installation_root=before[1],
                metadata_files=files)


def _installation_identity(name, search_path=None):
    # distribution(name) dispatches through third-party sys.meta_path finders.
    # A compat shim may intentionally expose virtual public Torch metadata;
    # this guard instead measures the actual installed filesystem identities.
    paths = _installation_search_path() if search_path is None else search_path
    context = DistributionFinder.Context(name=name, path=paths)
    distributions = list(MetadataPathFinder.find_distributions(context))
    if not distributions:
        raise importlib.metadata.PackageNotFoundError(name)
    candidates = []
    for dist in distributions:
        # Keep standard-library path discovery order, including duplicates.
        # Archive/virtual metadata cannot silently stand in for a real directory.
        actual = PathDistribution(Path(dist._path))
        candidates.append(_path_installation_identity(name, actual))
    return dict(candidates[0], metadata_discovery='stdlib filesystem MetadataPathFinder/PathDistribution',
                distribution_candidates=candidates)


def _installation_search_path():
    # Empty and relative entries bind to this snapshot's actual cwd. Python's
    # module path ignores non-string entries; do not invoke arbitrary __fspath__.
    return [os.path.abspath(value or os.curdir) for value in sys.path if isinstance(value, str)]


def installation_snapshot(names):
    """Read only selected installed distributions; absent optional packages are None.

    This metadata identity guard does not import packages or rehash all runtime
    payloads. Existing source/RECORD ownership and device checks remain required.
    """
    # Do not call unrelated meta-path finder hooks, even for invalidation.
    MetadataPathFinder().invalidate_caches()
    search_path = _installation_search_path()
    identities, errors = {}, {}
    for name in names:
        try:
            identities[name] = _installation_identity(name, search_path)
        except importlib.metadata.PackageNotFoundError:
            identities[name] = None
        except Exception as failure:
            identities[name] = None
            # Exception text could include an installer URL. Preserve only type.
            errors[name] = {'error_type': type(failure).__name__}
    return identities, errors


def installation_receipt_valid(record):
    """Reject contradictory metadata in a nominally successful worker receipt."""
    try:
        from unit_profiles import verify_record
        verify_record(record)
    except (ValueError, OSError, KeyError, TypeError):
        return False
    scope = record.get('installation_identity_scope')
    required = record.get('installation_identity_required')
    before, after = (record.get('installation_identity_' + phase) for phase in ('before', 'after'))
    recipe = record.get('recipe_versions')
    if (record.get('installation_identity_verified') is not True
            or not isinstance(scope, list) or not all(isinstance(name, str) for name in scope)
            or scope != sorted(set(scope)) or not isinstance(before, dict) or not isinstance(after, dict)
            or not isinstance(required, list) or not all(isinstance(name, str) for name in required)
            or required != sorted(set(required)) or not set(required).issubset(scope)
            or not all(isinstance(before.get(name), dict) for name in required)
            or set(before) != set(scope) or before != after
            or record.get('installation_identity_errors') != {'before': {}, 'after': {}}
            or not isinstance(recipe, dict) or not recipe or record.get('runtime_guard_errors')):
        return False
    expected = {_canonical_distribution(name): value for name, value in recipe.items()}
    return (record.get('recipe_versions_before') == record.get('recipe_versions_after') == expected
            and set(expected).issubset(required)
            and runtime_projection.receipt_valid(record)
            and all(isinstance(before.get(name), dict) and before[name].get('version') == version
                    for name, version in expected.items()))


@contextmanager
def _installation_guard(config, record, required=(), state=None):
    import copy
    state = {} if state is None else state
    expected = {_canonical_distribution(name): value for name, value in config['recipe_versions'].items()}
    extras = config.get('_unit_extra_versions', {})
    all_expected = dict(expected, **extras)
    required = sorted(set(all_expected) | {_canonical_distribution(name) for name in required})
    names = sorted(set(required) | set(_INSTALLATION_DEPENDENCIES) |
                   {_canonical_distribution(config['package'])})
    if config.get('_unit_integration'):
        names = sorted(set(names) | {'jittor-ms-swift'})
    record['installation_identity_scope'] = names
    record['installation_identity_required'] = required
    record['installation_search_path_before'] = _installation_search_path()
    before, before_errors = installation_snapshot(names)
    state['before'] = copy.deepcopy(before)
    record['installation_discovery'] = {'before':copy.deepcopy(before)}
    record['installation_identity_before'] = copy.deepcopy(before)
    record['installation_identity_errors'] = {'before': before_errors}

    def versions(snapshot):
        return {name: snapshot[name]['version'] if snapshot.get(name) else None for name in expected}

    record['recipe_versions_before'] = versions(before)
    try:
        if before_errors:
            raise RuntimeError('Cannot bind installed companion metadata before execution')
        if any(before[name] is None for name in required):
            raise RuntimeError('Missing required runtime installation metadata before execution')
        if any(before[name]['version'] != version for name, version in extras.items()):
            raise RuntimeError('Installed profile extra versions differ')
        if record['recipe_versions_before'] != expected:
            raise RuntimeError('Installed companion recipe versions differ: ' + repr(record['recipe_versions_before']))
        yield
    finally:
        primary = sys.exc_info()[1]
        spawn_error = None
        try:
            runtime_projection.close_spawn_path_isolation(record, state.get('spawn_isolation'))
        except Exception as failure:
            spawn_error = failure
            record.setdefault('runtime_guard_errors', []).append({
                'guard': 'runtime_spawn_path_isolation', 'error_type': type(failure).__name__})
        record['installation_search_path_after'] = _installation_search_path()
        after, after_errors = installation_snapshot(names)
        record_changed = record.get('installation_discovery',{}).get('before') != state['before']
        record['installation_discovery'] = {'before':copy.deepcopy(state['before']),'after':after}
        projection_error = spawn_error
        proof = state.get('projection')
        if proof is not None:
            try:
                actual = runtime_projection.capture(record,*state['owners'])
                record['runtime_metadata_projection_after'] = actual
                if (runtime_projection.stable_identity(actual) != runtime_projection.stable_identity(proof)
                        or record.get('runtime_metadata_projection') != proof):
                    raise ValueError('Runtime metadata projection or observer ledger changed')
                record['runtime_metadata_projection_timestamp_delta'] = runtime_projection.timestamp_delta(proof,actual)
                if (record.get('installation_bootstrap_discovery') != state['bootstrap_discovery'] or
                        record.get('installation_bootstrap_identity') != state['bootstrap_identity']):
                    raise ValueError('Bootstrap installation evidence changed')
                before = runtime_projection.installed_scope(before,proof)
                after = runtime_projection.installed_scope(after,actual)
            except Exception as failure:
                projection_error = failure
                record.setdefault('runtime_guard_errors',[]).append({
                    'guard':'runtime_metadata_projection','error_type':type(failure).__name__})
        record['installation_identity_before'] = before
        record['installation_identity_after'] = after
        record['installation_identity_errors']['after'] = after_errors
        record['recipe_versions_after'] = versions(after)
        changes = {}
        for name in names:
            old, new = before[name], after[name]
            if old != new:
                changes[name] = ('appeared' if old is None else 'disappeared') if old is None or new is None else [
                    field for field in sorted(set(old) | set(new)) if old.get(field) != new.get(field)]
        record['installation_identity_changes'] = changes
        if record_changed:
            record.setdefault('runtime_guard_errors',[]).append({'guard':'installation_identity','error_type':'RecordChanged'})
        verified = (not changes and not before_errors and not after_errors and projection_error is None and not record_changed
                    and all(before[name] is not None and after[name] is not None for name in required)
                    and record['recipe_versions_before'] == record['recipe_versions_after'] == expected
                    and all(after.get(name) and after[name]['version'] == version for name, version in extras.items()))
        record['installation_identity_verified'] = bool(verified)
        if not verified:
            record.setdefault('runtime_guard_errors', []).append({
                'guard': 'installation_identity', 'error_type': 'RuntimeError',
                'error': 'Companion recipe or installation metadata is invalid or changed',
                'changed_distributions': sorted(changes)})
            if primary is None:
                raise RuntimeError('Companion recipe or installation identity changed during execution')


def _bind_runtime_projection(record,state,owners):
    """Seal trusted bootstrap facts before pytest can import original test code."""
    import copy
    proof = runtime_projection.capture(record,*owners)
    runtime_projection.validate_original_roots(state['before'],proof)
    state.update(projection=copy.deepcopy(proof),owners=owners)
    if proof is not None:
        record['runtime_metadata_projection'] = copy.deepcopy(proof)
    names=record['installation_identity_scope']
    raw,errors=installation_snapshot(names)
    state['bootstrap_discovery'] = copy.deepcopy(raw)
    record['installation_bootstrap_discovery'] = copy.deepcopy(raw)
    before=runtime_projection.installed_scope(state['before'],proof)
    installed=runtime_projection.installed_scope(raw,proof)
    state['bootstrap_identity'] = copy.deepcopy(installed)
    record['installation_bootstrap_identity'] = copy.deepcopy(installed)
    if errors or installed != before:
        raise RuntimeError('Installation metadata changed during framework bootstrap')
    state['spawn_isolation'] = runtime_projection.bind_spawn_path_isolation(record, proof, owners)

def _source_matches(direct_url, commit):
    if not direct_url:
        return False
    source = json.loads(direct_url)
    vcs_commit = source.get('vcs_info', {}).get('commit_id')
    return vcs_commit == commit or commit in source.get('url', '')

def verify_backend(torch, backend, jt=None):
    native = jt is not None and issubclass(torch.Tensor, jt.Var)
    if (backend == 'jittor') != native:
        raise RuntimeError('Requested backend does not own torch.Tensor')
    if backend == 'torch' and (hasattr(torch, '_torch_compat_install_context') or not torch.Tensor.__module__.startswith('torch')):
        raise RuntimeError('Oracle tensor is not owned by PyTorch')

def verify_device(probe, device):
    if str(probe.device).split(':')[0] != tensor_device(device) or float(probe.item()) != 2.0:
        raise RuntimeError('Real tensor/device probe failed')

def synchronize(torch, jt, device):
    if jt is not None:
        jt.sync_all(device != 'cpu')
    elif device == 'cuda':
        torch.cuda.synchronize()
    elif platform_device(device) == 'ascend':
        torch.npu.synchronize()

@contextmanager
def _audio_input_scope(record):
    """Explicit SDK input adapter; disabled calls do not import the SDK."""
    selector = os.environ.get('JITTOR_SWIFT_AUDIO_INPUTS', '0')
    if selector == '0':
        yield
        return
    if selector != '1':
        raise ValueError('JITTOR_SWIFT_AUDIO_INPUTS must be unset, 0 or 1; got ' + repr(selector))
    from jittor_ms_swift.audio_inputs import qwen2_audio_processor_inputs
    with qwen2_audio_processor_inputs() as frontend:
        frontend['selector'] = {'environment': 'JITTOR_SWIFT_AUDIO_INPUTS', 'value': selector}
        frontend['module'] = 'jittor_ms_swift.audio_inputs'
        record['audio_token_frontend'] = frontend
        yield


@contextmanager
def _janus_device_scope(record, device):
    """Explicit private Janus CPU adapter; disabled calls do not import SDK."""
    selector = os.environ.get('JITTOR_SWIFT_JANUS_DEVICE_ALLOCATIONS', '0')
    if selector == '0':
        yield
        return
    if selector != '1':
        raise ValueError('JITTOR_SWIFT_JANUS_DEVICE_ALLOCATIONS must be unset, 0 or 1; got ' + repr(selector))
    if device != 'cpu':
        raise ValueError('Janus device allocation input adapter currently admits only CPU')
    from jittor_ms_swift.janus_inputs import janus_device_allocations
    with janus_device_allocations(device=device) as frontend:
        frontend['selector'] = {'environment': 'JITTOR_SWIFT_JANUS_DEVICE_ALLOCATIONS', 'value': selector}
        frontend['module'] = 'jittor_ms_swift.janus_inputs'
        record['janus_device_frontend'] = frontend
        yield


@contextmanager
def _runtime_body(backend, device, library, version, config, framework_profile, record):
    device = platform_device(device)
    import torch
    jt = None
    if backend == 'jittor':
        import jittor as jt
    verify_backend(torch, backend, jt or sys.modules.get('jittor'))
    if device == 'ascend' and backend == 'torch':
        import torch_npu
        if getattr(torch_npu, '__jittor_acl_facade__', False):
            raise RuntimeError('Oracle loaded the Jittor NPU facade')
    if device == 'ascend' and not torch.npu.is_available():
        raise RuntimeError('The allocated Ascend NPU is unavailable in the selected runtime')
    actual = importlib.metadata.version(library)
    if actual != version:
        raise RuntimeError('Expected %s==%s, got %s' % (library, version, actual))
    if device == 'cuda' and getattr(torch.version, 'hip', None):
        raise RuntimeError('CUDA runner does not accept ROCm; separate hardware validation required')
    if backend == 'jittor':
        from unit_recipe import candidate_recipe
    recipe = {name:importlib.metadata.version(name) for name in config['recipe_versions']}
    if recipe != config['recipe_versions']:
        raise RuntimeError('Installed companion recipe versions differ: '+repr(recipe))
    from upstream_inventory import verify_installed, SNAPSHOT
    origin = Path(importlib.util.find_spec('swift').origin).resolve().parent
    if SNAPSHOT == origin or SNAPSHOT in origin.parents:
        raise RuntimeError('Snapshot cannot serve as installed Swift')
    source_hashes = verify_installed(origin)
    if jt and device == 'cuda' and jt.capability.accelerator('cuda').evidence.get('build_backend') != 'cuda':
        raise RuntimeError('Requested CUDA but Jittor was built for another accelerator family')
    if jt and device == 'ascend' and jt.capability.accelerator('acl').evidence.get('build_backend') != 'acl':
        raise RuntimeError('Requested Ascend but Jittor was not built with ACL')
    scope = jt.runtime.scope(use_cuda=int(device != 'cpu'), backend_fallback='error') if jt else nullcontext()
    with scope:
        before = int(jt.core.backend_fallback_count()) if jt else None
        probe = torch.ones(2, device=tensor_device(device)).sum()
        if jt and not isinstance(probe, jt.Var):
            raise RuntimeError('Probe is not a Jittor tensor')
        # Scalar .item() is a deliberate host readback in Jittor. Bind the
        # materialized accelerator placement before that diagnostic boundary.
        probe_placement = verify_tensor(probe, device, jt)
        verify_device(probe, device)
        synchronize(torch, jt, device)
        accelerator = ascend_hardware(torch, jt) if device == 'ascend' else None
        record.update(backend=backend, device=device, library=library, library_version=actual,
                      torch_version=torch.__version__, torch_file=torch.__file__,
                      jittor_version=getattr(jt, '__version__', None), probe_device=str(probe.device),
                      platform_family=device, hardware=(accelerator['hardware'] if accelerator else torch.cuda.get_device_name() if device == 'cuda' else platform.machine() + ' / ' + (platform.processor() or 'CPU')),
                      placement_scope='Probe and parent-process fallback only; test workers and explicit alternate-device parameters require separate review.')
        record['probe_placement'] = probe_placement
        if accelerator:
            record['accelerator_evidence'] = accelerator
        record.update(recipe_versions=recipe, upstream_package_dir=str(origin), upstream_source_sha256=source_hashes)
        if backend == 'torch':
            record['torch_extension_sha256'] = native_extension(torch._C.__file__)['sha256']
        if jt:
            if framework_profile:
                record['framework_source_profile'] = framework_profile
            record['fallback_before'] = before
            record['compat_version'] = importlib.metadata.version('jittor-compat')
            record['integration_version'] = importlib.metadata.version(
                config['package'] if config.get('_unit_integration') else 'jittor-' + library)
            package = config['module']
            integration_origin = Path(importlib.util.find_spec(package).origin).parent
            from check_support import runtime_inventory
            record['runtime_source_sha256'] = runtime_inventory(integration_origin.parent, package)
            source_root = Path(__file__).resolve().parents[1]
            if config.get('_unit_integration'):
                source_root = source_root / config['_unit_integration']['source_root']
                if str((integration_origin/'__init__.py').resolve()) != record['unit_profile_integration_before']['module_file']:
                    raise RuntimeError('Selected integration module is not owned by its real distribution')
            expected_runtime = runtime_inventory(source_root, package)
            if record['runtime_source_sha256'] != expected_runtime:
                raise RuntimeError('Installed integration payload differs from checkout')
            direct = importlib.metadata.distribution('jittor').read_text('direct_url.json')
            declared = config['framework_source_commit']
            record['framework_source_commit'] = declared if _source_matches(direct, declared) else None
            compat_direct = importlib.metadata.distribution('jittor-compat').read_text('direct_url.json')
            record['compat_source_commit'] = declared if _source_matches(compat_direct, declared) else None
            if record['framework_source_commit'] != declared or record['compat_source_commit'] != declared or record['jittor_version'] != config['framework_version'] or record['compat_version'] != config['compat_version'] or record['integration_version'] != config['version']:
                raise RuntimeError('Candidate framework/compat/integration source or version differs from the fixed recipe')
            from training.protocol_runtime import _distribution_identity
            from unit_recipe import default_framework_archives
            import jittor.compat as compat
            archives = default_framework_archives(declared) if framework_profile is None else {}
            record['framework_identity'] = {name:_distribution_identity(
                name, module.__file__, declared, expected_archive=archives.get(name))
                for name, module in (('jittor', jt), ('jittor-compat', compat))}
            if framework_profile:
                from unit_recipe import validate_installed_changes
                validate_installed_changes(framework_profile, record['framework_identity'])
        try:
            with _audio_input_scope(record), _janus_device_scope(record, device):
                yield torch, jt, record
        finally:
            primary = sys.exc_info()[1]
            try:
                synchronize(torch, jt, device)
                if device == 'ascend':
                    record['accelerator_allocation_after'] = {name:os.environ.get(name) for name in
                        ('ASCEND_RT_VISIBLE_DEVICES', 'ASCEND_VISIBLE_DEVICES', 'SLURM_STEP_GPUS')}
                    record['accelerator_evidence_after'] = ascend_hardware(torch, jt)
                    for key in ('hardware', 'logical_device', 'physical_device', 'visible_physical_devices', 'device_count'):
                        if record['accelerator_evidence_after'][key] != accelerator[key]:
                            raise RuntimeError('Ascend device identity changed during execution: ' + key)
                actual_origin = Path(importlib.util.find_spec('swift').origin).resolve().parent
                if actual_origin != origin:
                    raise RuntimeError('Swift import origin changed during execution')
                record['upstream_source_after_sha256'] = verify_installed(actual_origin)
                if jt:
                    record['fallback_after'] = int(jt.core.backend_fallback_count())
                    if framework_profile:
                        base = json.loads((Path(__file__).resolve().parents[1]/'compatibility.json').read_text())
                        _, after_profile = candidate_recipe(base, 'ascend' if config.get('_unit_integration') else device)
                        record['framework_source_profile_after'] = after_profile
                        if after_profile != framework_profile:
                            raise RuntimeError('Ascend local unit source profile changed during execution')
                if jt and record['fallback_after'] != before:
                    raise RuntimeError('Unexpected backend fallback during execution')
            except Exception as failure:
                record.setdefault('runtime_guard_errors', []).append({
                    'guard': 'runtime_exit', 'error_type': type(failure).__name__, 'error': str(failure)})
                if primary is None:
                    raise


@contextmanager
def runtime(backend, device, library, version, record=None, profile=None, selected_nodes=None):
    """Verify selected installation identities across bootstrap and all exits.

    An optional shared record receives before/after facts even when bootstrap
    fails before the context yields. An original body exception stays primary.
    """
    device = platform_device(device)
    record = {} if record is None else record
    record.setdefault('pid',os.getpid())
    config = json.loads((Path(__file__).resolve().parents[1]/'compatibility.json').read_text())
    record.update(backend=backend, device=device, library=library, requested_library_version=version)
    from unit_profiles import resolve
    config, selected_profile = resolve(config, profile, selected_nodes, backend=backend)
    if profile is not None:
        import copy
        record['unit_profile'] = copy.deepcopy(selected_profile)
        record['selected_nodes'] = list(selected_nodes)
    required = ('torch',) + (('torch-npu',) if device == 'ascend' else ()) if backend == 'torch' else (
        'jittor', 'jittor-compat', config['package'])
    installation_state = {}
    with _installation_guard(config, record, required, installation_state):
        framework_profile = None
        if backend == 'jittor':
            from unit_recipe import candidate_recipe
            # The explicit modern recipe requires the C1 source contract even
            # for CPU processor inputs; this selects source, not tensor device.
            config, framework_profile = candidate_recipe(config, 'ascend' if config.get('_unit_integration') else device)
        try:
            if profile is not None and backend == 'jittor':
                from unit_profiles import check_candidate_requirements
                check_candidate_requirements(config, record)
                from unit_integration import capture, bind_import
                record['unit_profile_integration_before'] = capture(config, record)
                bind_import(config, record['unit_profile_integration_before'])
            with _runtime_body(backend, device, library, version, config, framework_profile, record) as values:
                if backend == 'jittor':
                    _bind_runtime_projection(record,installation_state,values[:2])
                yield values
        finally:
            primary = sys.exc_info()[1]
            if profile is not None:
                try:
                    if backend == 'jittor' and 'unit_profile_integration_before' in record:
                        from unit_integration import capture, bind_import
                        record['unit_profile_integration_after'] = capture(config, record)
                        bind_import(config, record['unit_profile_integration_after'])
                        if record['unit_profile_integration_after'] != record['unit_profile_integration_before']:
                            raise RuntimeError('Selected integration payload changed during execution')
                    _, after_profile = resolve(json.loads((Path(__file__).resolve().parents[1]/'compatibility.json').read_text()), profile, selected_nodes, backend=backend)
                    record['unit_profile_after'] = after_profile
                    if after_profile != selected_profile or record.get('unit_profile') != selected_profile:
                        raise RuntimeError('Unit profile declaration or receipt changed')
                except Exception as failure:
                    record.setdefault('runtime_guard_errors', []).append({'guard':'unit_profile','error_type':type(failure).__name__})
                    if primary is None:
                        raise
