"""Check the installed Swift payload against the pinned, distributable source lock."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK_SHA256 = "3edb46f6cc63974e59a329bde0b57a37bee21c85f3abd46f20edccbeb1dcf84b"
UPSTREAM_COMMIT = "ff5128777dd3dc5538f1a95fbcc29442c327d7d2"


def verify_installed(origin):
    lock_path = ROOT / "upstream/lock.json"
    raw = lock_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == LOCK_SHA256
    lock = json.loads(raw)
    assert lock["commit"] == UPSTREAM_COMMIT
    prefix = "source/swift/"
    expected = {name[len(prefix):]: digest for name, digest in lock["files_sha256"].items()
                if name.startswith(prefix)}
    assert expected
    origin = Path(origin)
    assert origin.is_dir() and not origin.is_symlink()
    actual = {}
    for path in sorted(origin.rglob("*")):
        assert not path.is_symlink(), path
        if not path.is_file():
            continue
        if path.parent.name == "__pycache__" and path.suffix == ".pyc" and (
                path.parent.parent / (path.name.split(".")[0] + ".py")).is_file():
            continue
        actual[path.relative_to(origin).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, "Installed Swift payload differs from pinned source"
    return actual
