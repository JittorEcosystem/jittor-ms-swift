"""Byte and JSON primitives. Validation policy stays with each caller."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path


@contextmanager
def unchanged_file(path, message):
    """Check object identity and the resolved name around a successful read."""
    path = Path(path)
    before, bound = path.stat(), path.resolve(strict=True)
    yield before, bound
    after = path.stat()
    fields = ('st_size', 'st_mtime_ns', 'st_ctime_ns', 'st_ino', 'st_dev', 'st_mode')
    if any(getattr(before, key) != getattr(after, key) for key in fields) or path.resolve(strict=True) != bound:
        raise ValueError(f'{message}: {path}')


def file_sha256(path, *, chunk_size=1024 * 1024):
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('Hash chunk size must be a positive integer')
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value, *, allow_nan=False):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=allow_nan)


def payload_sha256(value):
    # Existing processor and projection schemas use json.dumps' original number policy.
    return hashlib.sha256(canonical_json(value, allow_nan=True).encode('utf-8')).hexdigest()
