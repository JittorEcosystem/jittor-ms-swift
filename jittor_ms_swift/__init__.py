"""Version-pinned ms-swift integration metadata; no runtime hooks or patches."""
from importlib.metadata import (
    DistributionFinder, MetadataPathFinder, PackageNotFoundError, PathDistribution, version,
)
from pathlib import Path
import sys
import sysconfig

try:
    __version__ = version('jittor-ms-swift')
except PackageNotFoundError:
    __version__ = '2.0.0.dev1'

RECIPE = {'ms-swift':'4.5.2','transformers':'4.56.2','peft':'0.17.1','accelerate':'1.10.1','trl':'0.26.2','msgspec':'0.19.0','numpy':'1.26.4','pyarrow':'19.0.1','datasets':'3.6.0'}

# These are physical Native wheel distributions used only as dependencies;
# they are not the Jittor backend or the public TorchNamespace version.
CPU_BERT_GPTQ7_RECIPE = {
    'ms-swift': '4.5.2',
    'transformers': '5.4.0',
    'peft': '0.18.1',
    'accelerate': '1.16.0',
    'trl': '0.26.2',
    'numpy': '2.2.6',
    'pyarrow': '26.0.1',
    'datasets': '4.8.4',
    'torch': '2.10.0+cpu',
    'torchvision': '0.25.0+cpu',
    'torchao': '0.16.0',
    'optimum': '2.3.0',
    'gptqmodel': '7.0.0',
}
CPU_QUICK_TEACHER_MATH_RECIPE = {
    **CPU_BERT_GPTQ7_RECIPE,
    'msgspec': '0.23.0',
    'math-verify': '0.9.0',
    'latex2sympy2-extended': '1.11.0',
    'antlr4-python3-runtime': '4.13.2',
    'sympy': '1.14.0',
}

CPU_BERT_GPTQ7_SHIM_METADATA = {'torch': '2.11.0', 'torchvision': '0.26.0'}
CPU_BERT_GPTQ7_NAMESPACE_OWNER = '2.0.2'
RECIPE_PROFILES = {
    'default': RECIPE,
    'cpu-bert-gptq7': CPU_BERT_GPTQ7_RECIPE,
    'cpu-reward-internlm2-gptq7': CPU_BERT_GPTQ7_RECIPE,
    'cpu-quick-teacher-math': CPU_QUICK_TEACHER_MATH_RECIPE,
}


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


def check_versions(profile='default'):
    """Validate a named recipe; Candidate checks physical wheels and shim separately."""
    try:
        recipe = RECIPE_PROFILES[profile]
    except KeyError as error:
        raise ValueError(f'Unknown ms-swift integration recipe profile: {profile!r}') from error
    installed = {
        name: (_physical_distribution_version(name)
               if profile in ('cpu-bert-gptq7', 'cpu-reward-internlm2-gptq7', 'cpu-quick-teacher-math') and name in ('torch', 'torchvision')
               else version(name))
        for name in recipe
    }
    if installed != recipe:
        raise RuntimeError(
            f'Installed packages do not match recipe profile {profile!r}: ' + repr(installed))
    if profile in ('cpu-bert-gptq7', 'cpu-reward-internlm2-gptq7', 'cpu-quick-teacher-math'):
        _check_cpu_bert_gptq7_shim_identity()
    return installed
