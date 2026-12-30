"""Validate package metadata, RECORD, source bytes and artifact boundaries."""
import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import tomllib
import zipfile

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]

# Keep the SDK rebuildable without distributing the acceptance workspace.
# Check the release surface independently of the build tool's MANIFEST.in.
SDK_FILES = (
    "pyproject.toml", "MANIFEST.in", "README.md", "README.en.md", "LICENSE.txt", "AGENTS.md",
    "compatibility.json", "support/default-framework-archive.json",
    "docs/isolated-recipes.md", "docs/isolated-recipes.en.md",
    "docs/cpu-awq-explicit-backend.md", "docs/cpu-awq-explicit-backend.en.md",
    "tools/check_package.py", "tools/materialize_recipe.py", "tests/conftest.py",
    "tests/test_audio_inputs.py", "tests/test_awq_cpu_lifecycle.py", "tests/test_template_registry.py",
    "tests/test_recipe_consistency.py", "tests/test_package_boundaries.py",
)
WHEEL_METADATA = {"METADATA", "RECORD", "WHEEL", "top_level.txt", "LICENSE.txt", "licenses/LICENSE.txt"}
SOURCE_METADATA = {"PKG-INFO", "SOURCES.txt", "top_level.txt", "requires.txt", "dependency_links.txt"}


def _metadata(payload, project):
    message = BytesParser().parsebytes(payload)
    assert message["Name"] == project["name"] and message["Version"] == project["version"]
    expected = [Requirement(item) for item in project["dependencies"]]
    optional = project.get("optional-dependencies", {})
    assert sorted(message.get_all("Provides-Extra", [])) == sorted(optional)
    for extra, pins in optional.items():
        expected.extend(Requirement(f'{item} ; extra == "{extra}"') for item in pins)
    actual = [Requirement(item) for item in message.get_all("Requires-Dist", [])]
    assert len(actual) == len(set(actual)) == len(expected)
    assert set(actual) == set(expected)
    assert all(not dep.url or dep.url.startswith("https://") for dep in actual)


def _safe(path):
    name = PurePosixPath(path)
    return (path and not name.is_absolute() and ".." not in name.parts
            and "\\" not in path and ":" not in path and "__pycache__" not in name.parts
            and name.suffix not in (".pyc", ".pyo", ".pyd", ".so"))


def _check_wheel(wheel, project, module, expected):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names)) and all(map(_safe, names))
        meta, = [name for name in names if name.endswith(".dist-info/METADATA")]
        info = meta.split("/", 1)[0]
        assert all(name.split("/", 1)[0] in (module, info) for name in names)
        metadata = {name.split("/", 1)[1] for name in names if name.startswith(info + "/")}
        assert {"METADATA", "RECORD", "WHEEL"} <= metadata <= WHEEL_METADATA, metadata - WHEEL_METADATA
        files = {name for name in names if name.startswith(module + "/")}
        assert files == {name for name in expected if name.startswith(module + "/") and name.endswith(".py")}
        for name in files:
            assert archive.read(name) == expected[name].read_bytes(), name
        _metadata(archive.read(meta), project)
        record = info + "/RECORD"
        rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
        assert len(rows) == len(names) and {row[0] for row in rows} == set(names)
        for name, digest, size in rows:
            if name == record:
                assert digest == size == ""
                continue
            data = archive.read(name)
            assert int(size) == len(data)
            assert digest == "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")


def _check_sdist(sdist, project, expected):
    with tarfile.open(sdist) as archive:
        rows = archive.getmembers()
        assert len(rows) == len({member.name for member in rows})
        assert all((m.isdir() or m.isfile()) and _safe(m.name) for m in rows)
        assert len({m.name.split("/")[0] for m in rows}) == 1
        members = {m.name.split("/", 1)[1]: m for m in rows if m.isfile()}
        egg = project["name"].replace("-", "_") + ".egg-info/"
        assert {k for k in members if k.endswith(".py")} == {k for k in expected if k.endswith(".py")}
        generated = {"PKG-INFO", "setup.cfg"} | {egg + name for name in SOURCE_METADATA}
        unexpected = set(members) - expected.keys() - generated
        assert not unexpected, sorted(unexpected)
        for name, path in expected.items():
            assert archive.extractfile(members[name]).read() == path.read_bytes(), name
        _metadata(archive.extractfile(members["PKG-INFO"]).read(), project)


def _sources(root, paths):
    expected = {}
    for relative in paths:
        entry = root / relative
        assert entry.exists(), relative
        for path in entry.rglob("*") if entry.is_dir() else [entry]:
            if path.is_file() and "__pycache__" not in path.parts:
                assert not path.is_symlink(), path
                expected[path.relative_to(root).as_posix()] = path
    return expected


def _artifacts(artifacts, project, module, sources):
    wheels, sdists = list(artifacts.glob("*.whl")), list(artifacts.glob("*.tar.gz"))
    assert len(wheels) == len(sdists) == 1
    _check_wheel(wheels[0], project, module, sources)
    _check_sdist(sdists[0], project, sources)


def check_recipe(artifacts):
    from unit_profiles import resolve
    from unit_integration import _requirements, source_inventory

    compat = json.loads((ROOT / "compatibility.json").read_bytes())
    profiles = json.loads((ROOT / "support/unit-profiles.json").read_bytes())["profiles"]
    name = "modern-processor-only"
    config, _ = resolve(compat, name, list(profiles[name]["files"]), backend="jittor")
    selection = config["_unit_integration"]
    root = ROOT / selection["source_root"]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["name"] == selection["package"] and project["version"] == selection["version"]
    assert _requirements(project["dependencies"]) and source_inventory(selection)
    if artifacts:
        _artifacts(artifacts, project, selection["module"], _sources(root, ["."]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--recipe", choices=["modern-processor"])
    args = parser.parse_args()
    if args.recipe:
        check_recipe(args.artifacts)
        print("Independent dependency recipe metadata, RECORD, source bytes and artifact boundaries verified")
        return
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    compat = json.loads((ROOT / "compatibility.json").read_bytes())
    assert project["name"] == compat["package"] == "jittor-ms-swift"
    assert project["version"] == compat["version"]
    assert not project.get("entry-points") and not project.get("scripts")
    assert compat["private_adapter_required"] is False
    if args.artifacts:
        expected = _sources(ROOT, [*SDK_FILES, compat["module"]])
        _artifacts(args.artifacts, project, compat["module"], expected)
    print("Inert package, no-patch ownership and artifact contents verified")


if __name__ == "__main__":
    main()
