"""Version-pinned ms-swift integration metadata; no runtime hooks or patches."""
from importlib.metadata import (
    DistributionFinder, MetadataPathFinder, PackageNotFoundError, PathDistribution, version,
)
from pathlib import Path
import sys
import sysconfig

# Preserve the named recipe exports used by existing clients.
from ._recipes import (
    CPU_BERT_GPTQ7_RECIPE as CPU_BERT_GPTQ7_RECIPE,
    CPU_GPTQ_PROFILES,
    CPU_QUICK_TEACHER_MATH_RECIPE as CPU_QUICK_TEACHER_MATH_RECIPE,
    RECIPE as RECIPE,
    RECIPE_PROFILES,
    profile_version,
)

try:
    __version__ = version('jittor-ms-swift')
except PackageNotFoundError:
    __version__ = '2.0.0.dev1'

CPU_BERT_GPTQ7_SHIM_METADATA = {'torch': '2.11.0', 'torchvision': '0.26.0'}
CPU_BERT_GPTQ7_NAMESPACE_OWNER = '2.0.2'


def _physical_distribution_version(name):
    """Read the wheel installed in this prefix, bypassing shim metadata finders."""
    search_path = [str(Path(value or sys.path[0]).absolute())
                   for value in sys.path if isinstance(value, str)]
    context = DistributionFinder.Context(name=name, path=search_path)
    site = Path(sysconfig.get_path('purelib')).resolve()
    matches = []
    for distribution in MetadataPathFinder.find_distributions(context):
        path = Path(distribution._path).resolve()
        if path.parent == site:
            matches.append(PathDistribution(path).version)
    if len(matches) != 1:
        raise RuntimeError(
            f'Expected one physical {name} distribution in this prefix site, found {len(matches)}')
    return matches[0]


def _check_cpu_bert_gptq7_shim_identity():
    namespace = sys.modules.get('torch')
    if namespace is None or type(namespace).__name__ != 'TorchNamespace':
        raise RuntimeError('CPU BERT GPTQ7 profile requires an active Jittor TorchNamespace')
    owner = getattr(namespace, 'owner', None)
    owner_version = getattr(owner, '__version__', None)
    finders = [finder for finder in sys.meta_path
               if (type(finder).__name__ == 'TorchDistributionFinder'
                   and type(finder).__module__.endswith('torch_metadata'))]
    if len(finders) != 1 or owner_version != CPU_BERT_GPTQ7_NAMESPACE_OWNER:
        raise RuntimeError(
            'Candidate namespace owner or shim metadata publisher is not the reviewed Jittor identity')
    advertised = {name: version(name) for name in CPU_BERT_GPTQ7_SHIM_METADATA}
    if advertised != CPU_BERT_GPTQ7_SHIM_METADATA:
        raise RuntimeError('Jittor shim distribution metadata differs: ' + repr(advertised))
    return {
        'namespace_type': type(namespace).__name__,
        'owner_version': owner_version,
        'advertised_shim_metadata': advertised,
    }


def check_versions(profile=None):
    """Check installed distributions against the selected integration profile."""
    base, _, suffix = __version__.partition("+")
    if suffix.startswith("profile."):
        selected = suffix[len("profile."):].replace(".", "-")
        if (profile_version(base, selected) != __version__
                or (profile is not None and selected != profile)):
            raise ValueError(f"Installed recipe {selected!r} differs from requested profile {profile!r}")
        profile = selected
    elif profile is None:
        profile = "default"
    try:
        recipe = RECIPE_PROFILES[profile]
    except KeyError as error:
        raise ValueError(f'Unknown ms-swift integration recipe profile: {profile!r}') from error
    installed = {
        name: (_physical_distribution_version(name)
               if name in CPU_BERT_GPTQ7_SHIM_METADATA
               else version(name))
        for name in recipe
    }
    if installed != recipe:
        raise RuntimeError(
            f'Installed packages do not match recipe profile {profile!r}: ' + repr(installed))
    if profile in CPU_GPTQ_PROFILES:
        _check_cpu_bert_gptq7_shim_identity()
    return installed
