"""Explicit backend identity and device scopes shared by numerical tools."""
from contextlib import contextmanager, nullcontext
import importlib.metadata
import sys
import platform
import importlib.util
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit


def direct_url_matches_commit(direct_url, expected_commit):
    """Check a PEP 610 receipt against a pinned source revision.

    VCS installs record the resolved revision in ``vcs_info.commit_id``;
    source archives instead encode the pin as an exact URL path component.
    Unverifiable local/editable installs fail closed.
    """
    if not isinstance(direct_url, str) or not expected_commit:
        return False
    try:
        receipt = json.loads(direct_url)
    except (TypeError, ValueError):
        return False
    if not isinstance(receipt, dict):
        return False

    vcs_info = receipt.get('vcs_info')
    if vcs_info is not None:
        return (isinstance(vcs_info, dict) and vcs_info.get('vcs') == 'git'
                and vcs_info.get('commit_id') == expected_commit)

    if not isinstance(receipt.get('archive_info'), dict):
        return False
    url = receipt.get('url')
    if not isinstance(url, str):
        return False
    path_components = [part for part in unquote(urlsplit(url).path).split('/') if part]
    return expected_commit in path_components

def verify_backend(torch, backend, jt=None):
    native = jt is not None and issubclass(torch.Tensor, jt.Var)
    if (backend == 'jittor') != native:
        raise RuntimeError('Requested backend does not own torch.Tensor')
    if backend == 'torch' and (hasattr(torch, '_torch_compat_install_context') or not torch.Tensor.__module__.startswith('torch')):
        raise RuntimeError('Oracle tensor is not owned by PyTorch')

def verify_device(probe, device):
    if str(probe.device).split(':')[0] != device or float(probe.item()) != 2.0:
        raise RuntimeError('Real tensor/device probe failed')

def synchronize(torch, jt, device):
    if jt is not None:
        jt.sync_all()
    elif device == 'cuda':
        torch.cuda.synchronize()

@contextmanager
def runtime(backend, device, library, version):
    import torch
    jt = None
    if backend == 'jittor':
        import jittor as jt
    verify_backend(torch, backend, jt or sys.modules.get('jittor'))
    actual = importlib.metadata.version(library)
    if actual != version:
        raise RuntimeError('Expected %s==%s, got %s' % (library, version, actual))
    if device == 'cuda' and getattr(torch.version, 'hip', None):
        raise RuntimeError('CUDA runner does not accept ROCm; separate hardware validation required')
    config = json.loads((Path(__file__).resolve().parents[1]/'compatibility.json').read_text())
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
    scope = jt.runtime.scope(use_cuda=int(device == 'cuda'), backend_fallback='error') if jt else nullcontext()
    with scope:
        before = int(jt.core.backend_fallback_count()) if jt else None
        probe = torch.ones(2, device=device).sum()
        if jt and not isinstance(probe, jt.Var):
            raise RuntimeError('Probe is not a Jittor tensor')
        verify_device(probe, device)
        synchronize(torch, jt, device)
        record = dict(backend=backend, device=device, library=library, library_version=actual,
                      torch_version=torch.__version__, torch_file=torch.__file__,
                      jittor_version=getattr(jt, '__version__', None), probe_device=str(probe.device),
                      platform_family=device, hardware=(torch.cuda.get_device_name() if device == 'cuda' else platform.machine() + ' / ' + (platform.processor() or 'CPU')),
                      placement_scope='Probe and parent-process fallback only; test workers and explicit alternate-device parameters require separate review.')
        record.update(recipe_versions=recipe, upstream_package_dir=str(origin), upstream_source_sha256=source_hashes)
        if backend == 'torch':
            import hashlib
            extension = Path(torch._C.__file__)
            if not extension.is_file() or not any(str(extension).endswith(suffix) for suffix in __import__('importlib.machinery',fromlist=['EXTENSION_SUFFIXES']).EXTENSION_SUFFIXES):
                raise RuntimeError('Oracle torch._C is not a native extension')
            record['torch_extension_sha256'] = hashlib.sha256(extension.read_bytes()).hexdigest()
        if jt:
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
            declared = json.loads((Path(__file__).resolve().parents[1]/'compatibility.json').read_text())['framework_source_commit']
            record['framework_source_commit'] = (
                declared if direct_url_matches_commit(direct, declared) else None)
            compat_direct = importlib.metadata.distribution('jittor-compat').read_text('direct_url.json')
            record['compat_source_commit'] = (
                declared if direct_url_matches_commit(compat_direct, declared) else None)
            if record['framework_source_commit'] != declared or record['compat_source_commit'] != declared or record['jittor_version'] != config['framework_version'] or record['compat_version'] != config['compat_version'] or record['integration_version'] != config['version']:
                raise RuntimeError('Candidate framework/compat/integration source or version differs from the fixed recipe')
        try:
            yield torch, jt, record
        finally:
            synchronize(torch, jt, device)
            actual_origin = Path(importlib.util.find_spec('swift').origin).resolve().parent
            if actual_origin != origin:
                raise RuntimeError('Swift import origin changed during execution')
            record['upstream_source_after_sha256'] = verify_installed(actual_origin)
            if jt:
                record['fallback_after'] = int(jt.core.backend_fallback_count())
            if jt and record['fallback_after'] != before:
                raise RuntimeError('Unexpected backend fallback during execution')
