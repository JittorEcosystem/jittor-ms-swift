"""Reject the version and source drift that made the fixed recipe unusable."""
import hashlib
from importlib.metadata import PackageNotFoundError
import json
import subprocess
from pathlib import Path
import tomllib

import pytest

import jittor_ms_swift
import check_package
import materialize_recipe as generator

ROOT = Path(__file__).resolve().parents[1]


def test_installed_version_guard_matches_the_single_declared_recipe(monkeypatch):
    recipe = json.loads((ROOT / 'compatibility.json').read_text(encoding='utf-8'))['recipe_versions']
    assert recipe['trl'] == '0.26.2'
    assert jittor_ms_swift.RECIPE == recipe
    monkeypatch.setattr(jittor_ms_swift, 'version', recipe.__getitem__)
    assert jittor_ms_swift.check_versions() == recipe


@pytest.mark.parametrize("profile", sorted(jittor_ms_swift.RECIPE_PROFILES))
def test_versions_are_checked_from_distribution_metadata(monkeypatch, profile):
    expected = dict(jittor_ms_swift.RECIPE_PROFILES[profile])
    queried = []
    def physical(name):
        queried.append(name)
        return expected[name]
    monkeypatch.setattr(jittor_ms_swift, "version", expected.__getitem__)
    monkeypatch.setattr(jittor_ms_swift, "_physical_distribution_version", physical)
    namespace_checks = []
    monkeypatch.setattr(jittor_ms_swift, "_check_cpu_bert_gptq7_shim_identity",
                        lambda: namespace_checks.append(profile))
    assert jittor_ms_swift.check_versions(profile) == expected
    assert set(queried) == {"torch", "torchvision"}.intersection(expected)
    assert namespace_checks == ([profile] if profile in jittor_ms_swift.CPU_GPTQ_PROFILES else [])


VL_PINS = {
    "transformers": "5.10.4", "peft": "0.19.1", "accelerate": "1.13.0",
    "trl": "0.29.1", "msgspec": "0.23.0", "numpy": "2.3.5",
}


@pytest.mark.parametrize("name", sorted(VL_PINS))
def test_vl_rejects_one_stale_distribution(monkeypatch, name):
    versions = dict(jittor_ms_swift.RECIPE_PROFILES["cpu-vllm029"])
    assert VL_PINS.items() <= versions.items()
    versions[name] = jittor_ms_swift.RECIPE_PROFILES["npu-gkd"][name]
    monkeypatch.setattr(jittor_ms_swift, "version", versions.__getitem__)
    monkeypatch.setattr(jittor_ms_swift, "_physical_distribution_version", versions.__getitem__)
    with pytest.raises(RuntimeError, match="cpu-vllm029"):
        jittor_ms_swift.check_versions("cpu-vllm029")


def test_private_wheel_selects_only_its_profile(monkeypatch):
    name = "npu-ocr451"
    values = jittor_ms_swift.RECIPE_PROFILES[name]
    version = jittor_ms_swift.profile_version("2.0.0.dev1", name)
    monkeypatch.setattr(jittor_ms_swift, "__version__", version)
    monkeypatch.setattr(jittor_ms_swift, "version", values.__getitem__)
    monkeypatch.setattr(jittor_ms_swift, "_physical_distribution_version", values.__getitem__)
    assert jittor_ms_swift.check_versions() == values
    # Even equal companion pins are not interchangeable source identities.
    with pytest.raises(ValueError, match="differs"):
        jittor_ms_swift.check_versions("npu-caption451")
    def absent(_):
        raise PackageNotFoundError("transformers")
    monkeypatch.setattr(jittor_ms_swift, "version", absent)
    with pytest.raises(PackageNotFoundError):
        jittor_ms_swift.check_versions()


@pytest.mark.parametrize("profile", generator.AVAILABLE)
def test_projects_are_derived_from_pins(tmp_path, monkeypatch, profile):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    calls = []
    def exact_git(repo, revision, label):
        calls.append((revision, label))
        return f"git+file:///fixture/{label}@{revision}"
    monkeypatch.setattr(generator, "_git_url", exact_git)
    pins = jittor_ms_swift.RECIPE_PROFILES[profile]
    options = {}
    if "vllm" in pins:
        wheel = tmp_path / f"vllm-{pins['vllm']}-py3-none-any.whl"
        wheel.write_bytes(b"wheel identity fixture")
        monkeypatch.setitem(generator.VLLM_DIGESTS, pins["vllm"], hashlib.sha256(wheel.read_bytes()).hexdigest())
        options["vllm_wheel"] = wheel
    for backend in ["native", "jittor"]:
        output = tmp_path / backend
        if backend == "jittor" and profile in generator.NATIVE_ONLY:
            with pytest.raises(ValueError, match="Only a Native"):
                generator.materialize(output, profile, backend, **options)
            assert not output.exists()
            continue
        generator.materialize(output, profile, backend, **options)
        project = tomllib.loads((output / "pyproject.toml").read_text())["project"]
        assert project["version"] == jittor_ms_swift.profile_version(generator.COMPAT["version"], profile)
        roots = [Requirement(value) for value in project["dependencies"]]
        deps = {canonicalize_name(item.name): item for item in roots}
        assert len(roots) == len(deps)
        expected = set(pins)
        if backend == "jittor":
            expected.update({"jittor", "jittor-compat"})
            assert (output / "jittor_ms_swift/_recipes.py").read_bytes() == (ROOT / "jittor_ms_swift/_recipes.py").read_bytes()
            assert deps["jittor-compat"].url.startswith(deps["jittor"].url)
            assert deps["jittor-compat"].url.endswith("subdirectory=compat")
            if profile != "default":
                assert deps["jittor"].url.endswith(generator.CORE[profile])
        else:
            assert not (output / "jittor_ms_swift").exists()
            if profile in {"npu-ocr446", "npu-ocr451", "npu-caption451", "npu-moe54"}:
                expected.add("deepspeed")
                assert str(deps["deepspeed"].specifier) == "==0.19.7"
        assert set(deps) == expected
        for name, pin in pins.items():
            if deps[name].url is None:
                assert str(deps[name].specifier) == "==" + pin
            elif name == "ms-swift":
                source = generator.SWIFT_GIT if profile in generator.PRIVATE_SWIFT else generator.SWIFT_ARCHIVE
                assert deps[name].url.endswith(source)
            elif name == "autoawq":
                assert deps[name].url.endswith(generator.AUTOAWQ_GIT)
            elif name == "vllm":
                assert deps[name].url.endswith(generator.VLLM_DIGESTS[pin])
            else:
                assert deps[name].url.endswith(generator.STRUCTBERT_WHEELS[name])
                assert pin.replace("+", "%2B") in deps[name].url


def test_refuse_unverified_sources_and_in_tree_outputs(tmp_path):
    path = tmp_path / "new"
    with pytest.raises(ValueError, match="Core"):
        generator.materialize(path, "cpu-liger", "jittor")
    with pytest.raises(ValueError, match="Native profiles"):
        generator.materialize(path, "default", "native", core=tmp_path)
    with pytest.raises(ValueError, match="outside"):
        generator.materialize(ROOT / ".test-recipe", "default", "native")
    with pytest.raises(ValueError, match="source identity"):
        generator.materialize(path, "cpu-bert-gptq7", "jittor")
    with pytest.raises(ValueError, match="vLLM"):
        generator.materialize(path, "cpu-vllm029", "native")
    fake = tmp_path / "vllm-0.29.0+cpu-py3-none-any.whl"
    fake.write_bytes(b"fake")
    with pytest.raises(ValueError, match="SHA-256"):
        generator.materialize(path, "cpu-vllm029", "native", vllm_wheel=fake)
    with pytest.raises(ValueError, match="SHA-256"):
        generator.materialize(path, "default", "jittor", swift=fake)
    assert not path.exists()


def test_exact_git_commit_not_worktree_or_branch(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=Fixture",
                    "-c", "user.email=test@example.invalid", "commit", "-qm", "base", "--allow-empty"], check=True)
    head = subprocess.check_output(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True).strip()
    assert generator._git_url(tmp_path, head, "fixture").endswith("@" + head)
    with pytest.raises(subprocess.CalledProcessError):
        generator._git_url(tmp_path, "a" * 40, "fixture")


@pytest.mark.parametrize("change", ["name", "version", "dependencies", "url"])
def test_published_package_rejects_metadata_drift(change):
    project = {"name": "example", "version": "1.0", "dependencies": ["numpy==1.26.4"]}
    projected = dict(project)
    if change == "name":
        projected["name"] = "other"
    elif change == "version":
        projected["version"] = "2.0"
    elif change == "dependencies":
        projected["dependencies"] = ["numpy==2.3.5"]
    else:
        projected["dependencies"] = project["dependencies"] = ["numpy @ file:///private/build"]
    metadata = ("Name: {name}\nVersion: {version}\nRequires-Dist: {dependencies[0]}\n").format(**projected)
    with pytest.raises(AssertionError):
        check_package._metadata(metadata.encode(), project)
