"""Explicit backend identity and device scopes shared by numerical tools."""
from contextlib import contextmanager, nullcontext
import importlib.metadata
import os
import sys
import platform
import importlib.util
import json
from pathlib import Path
from device_runtime import ascend_hardware, native_extension, platform_device, tensor_device, verify_tensor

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
def runtime(backend, device, library, version):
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
    config = json.loads((Path(__file__).resolve().parents[1]/'compatibility.json').read_text())
    framework_profile = None
    if backend == 'jittor':
        from unit_recipe import candidate_recipe
        config, framework_profile = candidate_recipe(config, device)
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
        record = dict(backend=backend, device=device, library=library, library_version=actual,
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
            record['integration_version'] = importlib.metadata.version('jittor-' + library)
            package = config['module']
            integration_origin = Path(importlib.util.find_spec(package).origin).parent
            from check_support import runtime_inventory
            record['runtime_source_sha256'] = runtime_inventory(integration_origin.parent, package)
            expected_runtime = runtime_inventory(Path(__file__).resolve().parents[1], package)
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
            import jittor.compat as compat
            record['framework_identity'] = {name:_distribution_identity(name, module.__file__, declared)
                for name, module in (('jittor', jt), ('jittor-compat', compat))}
            if framework_profile:
                expected_blob = framework_profile['profile']['changed_files_sha256']['compat/torch/installers/core.py']
                installed_blob = record['framework_identity']['jittor-compat']['files_sha256'].get('jittor/compat/torch/installers/core.py')
                if installed_blob != expected_blob:
                    raise RuntimeError('Installed Ascend public-device fix differs from its source profile')
        try:
            yield torch, jt, record
        finally:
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
                    _, after_profile = candidate_recipe(base, device)
                    record['framework_source_profile_after'] = after_profile
                    if after_profile != framework_profile:
                        raise RuntimeError('Ascend local unit source profile changed during execution')
            if jt and record['fallback_after'] != before:
                raise RuntimeError('Unexpected backend fallback during execution')
