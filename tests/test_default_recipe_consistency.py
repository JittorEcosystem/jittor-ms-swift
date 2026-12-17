"""Default installation metadata must describe one unchanged companion recipe."""
import json
from pathlib import Path
import tomllib

import jittor_ms_swift

ROOT = Path(__file__).resolve().parents[1]


def test_default_recipe_declarations_agree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    compatibility = json.loads((ROOT / "compatibility.json").read_text())
    declared = {}
    for requirement in project["dependencies"]:
        if "==" in requirement:
            name, version = requirement.split("==", 1)
            declared[name] = version
    declared["ms-swift"] = compatibility["upstream_versions"][0]
    assert declared == compatibility["recipe_versions"] == jittor_ms_swift.RECIPE
    pin = compatibility["framework_source_commit"]
    for name, suffix in (("jittor", ""), ("jittor-compat", "#subdirectory=compat")):
        assert name + " @ https://codeload.github.com/King-Wood-Shen/jittor/tar.gz/" + pin + suffix in project["dependencies"]


def test_check_versions_accepts_complete_default_recipe(monkeypatch):
    expected = json.loads((ROOT / "compatibility.json").read_text())["recipe_versions"]
    seen = []

    def installed_version(name):
        seen.append(name)
        return expected[name]

    monkeypatch.setattr(jittor_ms_swift, "version", installed_version)
    assert jittor_ms_swift.check_versions() == expected
    assert set(seen) == set(expected)
