"""Preserve compiled products only;no weights,no cache-key rewriting."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile

out=Path(sys.argv[1])
root=Path(os.environ['JITTOR_HOME']).parent
archive=out/'compiled-runtime-cache.tar.gz'
def keep(info):
    if any(p=='tmp' or '.tmp.' in p or p.endswith('.lock') for p in Path(info.name).parts):return None
    return info
with tarfile.open(archive,'w:gz') as tf:
    for name in ['jit','torch','runtime','home','shim']:
        tf.add(root/name,arcname=root.name+'/'+name,recursive=True,filter=keep)
(out/'compiled-runtime-cache.json').write_text(json.dumps(dict(
    sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size,
    original_prefix=str(root),cache_keys_not_renamed=True,GPU_used_by_archive=0,
    optional_cache_only=True),indent=2)+'\n')
