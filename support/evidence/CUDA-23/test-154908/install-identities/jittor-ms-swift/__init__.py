"""Version-pinned ms-swift integration metadata; no runtime hooks or patches."""
from importlib.metadata import version
__version__ = '2.0.0.dev1'
RECIPE = {'ms-swift':'4.5.2','transformers':'4.56.2','peft':'0.17.1','accelerate':'1.10.1','trl':'0.26.2','msgspec':'0.19.0','numpy':'1.26.4','pyarrow':'19.0.1','datasets':'3.6.0'}

def check_versions():
    """Validate installed companion versions without importing tensor libraries."""
    installed = {name:version(name) for name in RECIPE}
    if installed != RECIPE:
        raise RuntimeError('Installed packages do not match the ms-swift recipe: '+repr(installed))
    return installed
