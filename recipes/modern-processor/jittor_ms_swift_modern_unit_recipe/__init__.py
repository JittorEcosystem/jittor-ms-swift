"""Dependency recipe metadata only; no SDK, runtime hooks or patches."""
from importlib.metadata import version

__version__ = '0.1.0'
RECIPE = {
    'jittor': '2.0.2', 'jittor-compat': '2.0.2', 'ms-swift': '4.5.2',
    'transformers': '5.15.1', 'peft': '0.19.1', 'accelerate': '1.10.1',
    'trl': '0.26.2', 'msgspec': '0.19.0', 'numpy': '1.26.4',
    'pyarrow': '19.0.1', 'datasets': '3.6.0', 'huggingface-hub': '1.5.0',
}


def check_versions():
    """Check actual installed companion metadata without importing frameworks."""
    installed = {name: version(name) for name in RECIPE}
    if installed != RECIPE:
        raise RuntimeError('Installed packages do not match the modern unit recipe: ' + repr(installed))
    return installed
