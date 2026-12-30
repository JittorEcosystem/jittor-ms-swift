"""Observe file identities at read time and enforce the checkout boundary."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable

from evidence_io import file_sha256, unchanged_file


@dataclass(frozen=True)
class AssetFiles:
    checkout: Path
    inspect_file: Callable[[Path], dict]

    def external(self, path):
        path = Path(path).expanduser().resolve(strict=True)
        if path == self.checkout or self.checkout in path.parents:
            raise ValueError('Input manifests and caches must be external to the checkout')
        return path


def checked_file(path):
    with unchanged_file(path, 'Input file changed during hashing') as (before, bound):
        digest = file_sha256(path, chunk_size=8 * 1024 * 1024)
    return {'bytes': before.st_size, 'sha256': digest, 'resolved_path': str(bound)}


def json_file(path):
    # Hash the very bytes parsed. A second read can observe a replacement.
    with unchanged_file(path, 'Input JSON changed during reading'):
        payload = path.read_bytes()
    return hashlib.sha256(payload).hexdigest(), json.loads(payload.decode('utf-8'))
