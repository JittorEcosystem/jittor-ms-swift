"""Strict task-local identity for packages installed from the existing 507 source tree."""
import base64
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import unquote, urlparse


def import_torch_shim():
    """Import Jittor's torch shim without the generic runner's VCS-only gate."""
    os.environ["JITTOR_TORCH_SHIM"] = "1"
    from _ecosystem_runner import _activate_package_site
    import jittor
    import torch
    if getattr(torch, "__name__", None) != "jittor" and not hasattr(torch, "_torch_compat_install_context"):
        raise RuntimeError("torch did not resolve to the Jittor compatibility shim")
    _activate_package_site()
    return torch, jittor


def _git_commit(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def _clean_tree(root):
    return subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip() == ""


def _record(name, module_file, expected_commit, source_root):
    dist = metadata.distribution(name)
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    parsed = urlparse(direct.get("url", ""))
    if parsed.scheme != "file":
        raise RuntimeError(f"{name} was not installed from the explicit local 507 source tree: {direct}")
    install_source = Path(unquote(parsed.path)).resolve()
    expected_source = source_root if name == "jittor" else source_root / "compat"
    if install_source != expected_source.resolve():
        raise RuntimeError(f"{name} install source differs: {install_source} != {expected_source}")
    if _git_commit(source_root) != expected_commit or not _clean_tree(source_root):
        raise RuntimeError(f"source checkout is not clean at pinned commit {expected_commit}: {source_root}")
    owned = "jittor/__init__.py" if name == "jittor" else "jittor/compat/__init__.py"
    installed_module = Path(dist.locate_file(owned)).resolve()
    imported_module = Path(module_file).resolve()
    if installed_module != imported_module:
        raise RuntimeError(f"imported {name} module is not owned by the installed distribution")

    files = {}
    for entry in dist.files or ():
        if entry.hash is None:
            continue
        path = Path(dist.locate_file(entry))
        data = path.read_bytes()
        actual_record = base64.urlsafe_b64encode(hashlib.new(entry.hash.mode, data).digest()).rstrip(b"=").decode()
        if actual_record != entry.hash.value:
            raise RuntimeError(f"installed RECORD hash mismatch for {name}: {entry}")
        files[str(entry)] = hashlib.sha256(data).hexdigest()
    record_path = Path(dist._path) / "RECORD"
    if owned not in files or not record_path.is_file():
        raise RuntimeError(f"incomplete installed RECORD for {name}")
    return {
        "version": dist.version,
        "commit": expected_commit,
        "install_method": "local_source_tree",
        "direct_url": direct,
        "source_root": str(source_root.resolve()),
        "source_commit": _git_commit(source_root),
        "files_sha256": files,
        "module_file": str(imported_module),
        "metadata_directory": str(Path(dist._path).resolve()),
        "record_sha256": hashlib.sha256(record_path.read_bytes()).hexdigest(),
    }


def framework_identity(jittor_module, compat_module, expected_commit, source_root):
    return {
        "jittor": _record("jittor", jittor_module.__file__, expected_commit, source_root),
        "jittor-compat": _record("jittor-compat", compat_module.__file__, expected_commit, source_root),
    }


def validate_framework_identity(value, expected_commit, source_root):
    if not isinstance(value, dict) or set(value) != {"jittor", "jittor-compat"}:
        raise RuntimeError("missing complete task-local framework source receipts")
    import jittor
    import jittor.compat
    actual = framework_identity(jittor, jittor.compat, expected_commit, source_root)
    if value != actual:
        raise RuntimeError("captured task-local framework receipts differ from installed sources")
