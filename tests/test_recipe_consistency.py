"""Reject the version and source drift that made the fixed recipe unusable."""
import json
from pathlib import Path
import tomllib

import jittor_ms_swift
import provision_training

ROOT = Path(__file__).resolve().parents[1]


def test_installed_version_guard_matches_the_single_declared_recipe(monkeypatch):
    recipe = json.loads((ROOT / 'compatibility.json').read_text(encoding='utf-8'))['recipe_versions']
    assert recipe['trl'] == '0.26.2'
    assert jittor_ms_swift.RECIPE == recipe
    monkeypatch.setattr(jittor_ms_swift, 'version', recipe.__getitem__)
    assert jittor_ms_swift.check_versions() == recipe


def test_provisioner_and_package_resolve_the_same_companions():
    recipe = json.loads((ROOT / 'compatibility.json').read_text(encoding='utf-8'))['recipe_versions']
    dependencies = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']['dependencies']
    for name, version in recipe.items():
        if name == 'ms-swift':
            continue
        assert f'{name}=={version}' in dependencies
        assert f'{name}=={version}' in provision_training.DEPENDENCIES


def test_training_protocol_uses_the_declared_framework_source():
    compatibility = json.loads((ROOT / 'compatibility.json').read_text(encoding='utf-8'))
    protocol = json.loads((ROOT / 'support/training-protocol.json').read_text(encoding='utf-8'))
    assert protocol['framework_source_commit'] == compatibility['framework_source_commit']
    assert protocol['upstream_commit'] == compatibility['upstream_commit']
    assert 'ascend' in protocol['devices']
