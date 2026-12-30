"""A self-consistent RECORD is insufficient to authorize extra archive members."""

import base64
import hashlib
import io
import tarfile
import zipfile

import pytest

import check_package


PROJECT = {"name": "demo", "version": "1", "dependencies": []}
METADATA = b"Metadata-Version: 2.1\nName: demo\nVersion: 1\n"


def _wheel(path, extra=None):
    info = "demo-1.dist-info/"
    files = {"demo/__init__.py": b"", info + "METADATA": METADATA, info + "WHEEL": b""}
    if extra:
        files[info + extra] = b"not part of the release"
    rows = []
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            rows.append(f"{name},sha256={digest},{len(data)}")
        record = info + "RECORD"
        archive.writestr(record, "\n".join([*rows, record + ",,"]) + "\n")


@pytest.mark.parametrize("extra", ["old-attempt.log", "evidence/private.json", "licenses/other.txt"])
def test_unexpected_metadata_is_not_distributable(tmp_path, extra):
    path = tmp_path / "demo.whl"
    source = tmp_path / "__init__.py"
    source.write_bytes(b"")
    expected = {"demo/__init__.py": source}
    _wheel(path)
    check_package._check_wheel(path, PROJECT, "demo", expected)
    _wheel(path, extra)
    with pytest.raises(AssertionError):
        check_package._check_wheel(path, PROJECT, "demo", expected)


def _source(path, extra=None):
    files = {"PKG-INFO": METADATA, "demo.egg-info/PKG-INFO": METADATA}
    if extra:
        files["demo.egg-info/" + extra] = b"not part of the release"
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo("demo-1/" + name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


@pytest.mark.parametrize("extra", ["stdout", "receipts/last.json", "shell.log"])
def test_extra_egg_info_does_not_bypass_source_checks(tmp_path, extra):
    path = tmp_path / "demo.tar.gz"
    _source(path)
    check_package._check_sdist(path, PROJECT, {})
    _source(path, extra)
    with pytest.raises(AssertionError):
        check_package._check_sdist(path, PROJECT, {})
