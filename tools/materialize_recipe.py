"""Generate a pinned, external project for ordinary pip resolution.

Run this tool from a source checkout. Only the generated project contains
machine-local URLs. Source selection never grants device qualification.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "jittor_ms_swift"
DECLARATIONS = runpy.run_path(str(PACKAGE / "_recipes.py"))
PROFILES = DECLARATIONS["RECIPE_PROFILES"]
COMPAT = json.loads((ROOT / "compatibility.json").read_bytes())
PUBLIC = json.loads((ROOT / "support/default-framework-archive.json").read_bytes())

# These commits identify the original source inputs, independently of
# installed package versions. Two historical GPTQ aliases have only version
# contracts, so the generator does not guess source pins for them.
CORE = {
    "cpu-quick-teacher-math": "96d8433c8f195512e2bf5e08de70e7f343be2d6e",
    "cpu-quick-teacher-math-extended": "87b29896e77285983a6b4368951d53daf50d9cd3",
    "cpu-audio-awq": "99635e440b8c4fb6bc610b9d61ee40bf22f607ff",
    "cpu-structbert-base3": "7245c78e2b16f43a6732c34c0caacb275fe9ffca",
    "cpu-liger": "b3b398e50b0e6e0dfc5520eac6c4c0d879eb4ec6",
    "npu-gkd": "ba6dcffcdbe6664cd7953b256662eb1eb486b374",
    "npu-ocr451": "0a22413644b2e35b50580785154bc9b2582460de",
    "npu-moe54": "2f40f21ff3ecb39b3cfa5a1003bc4d51318bf619",
    "cpu-vllm017-processor": "e6204917c3014615dbfcf43acdd4f7f415cbce4f",
    "cpu-vllm019-processor": "2d26856cd43d6c47a48416a760ccd7326af815d2",
    "cpu-vllm029": "a7d525c77e8f0d3b89ffca8cef20142647792ada",
}
NATIVE_ONLY = {"npu-caption451", "npu-ocr446"}
AVAILABLE = sorted({"default", *CORE, *NATIVE_ONLY})
PRIVATE_SWIFT = {
    "cpu-quick-teacher-math", "cpu-quick-teacher-math-extended", "cpu-audio-awq", "cpu-structbert-base3",
}
SWIFT_GIT = "141650441446324af8d9e0ba5964fbe750f4f029"
SWIFT_ARCHIVE = "a6c8da072ef0982e1024a44ea0cfeed9a1543595b1fad0f767fa73930a499ad2"
AUTOAWQ_GIT = "843de778b3198b4abc331767d73d3bdcd1636344"
VLLM_DIGESTS = {
    "0.17.1+empty": "5b5bb9af13b4293ce0fd4492b17abc130f514676c5ccb0b85b9f23ce0e150db0",
    "0.19.1+empty": "d65317704b5200a30034d6450a19dd0fe1ebf8534c082cc4c4bd603b0e23733d",
    "0.29.0+cpu": "4d22dac8259e7e24dbc615531c73cbd1a6d4b4214a3329ccddb7854f26c9dac8",
}
EXTRAS = {"math-verify": "[antlr4-13-2]", "latex2sympy2-extended": "[antlr4_13_2]"}
STRUCTBERT_WHEELS = {
    "torch": "b7cb1ec66cefb90fd7b676eac72cfda3b8d4e4d0cacd7a531963bc2e0a9710ab",
    "torchvision": "aa016ab73e06a886f72edc8929ed2ed4c85aaaa6e10500ecdef921b03129b19e",
}


def _git_url(path, commit, label):
    if not path or not path.is_dir():
        raise ValueError(f"Supply the pinned {label} Git repository")
    path = path.resolve()
    actual = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(path), "rev-parse", "--verify", commit + "^{commit}"],
        text=True,
    ).strip()
    if actual != commit:
        raise ValueError(f"Unexpected Git commit for {label}")
    return f"git+{path.as_uri()}@{commit}"


def _archive_url(path, digest, default=None):
    if path is None:
        if default is None:
            raise ValueError("Supply the exact archived wheel")
        uri = default
    else:
        if not path.is_file() or path.is_symlink():
            raise ValueError("Archive must be a regular file")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError("Archive SHA-256 differs from the pinned source")
        uri = path.resolve().as_uri()
    return uri + "#sha256=" + digest


def dependencies(profile, backend, *, core=None, swift=None, autoawq=None, vllm_wheel=None):
    if profile not in AVAILABLE or backend not in ("native", "jittor"):
        raise ValueError("Missing installation source identity")
    if backend == "native" and core is not None:
        raise ValueError("Native profiles cannot reference Core")
    if backend == "jittor" and profile in NATIVE_ONLY:
        raise ValueError("Only a Native source declaration exists for this profile")
    pins = PROFILES[profile]
    if ("autoawq" not in pins and autoawq is not None) or ("vllm" not in pins and vllm_wheel is not None):
        raise ValueError("Irrelevant source override")
    if profile in PRIVATE_SWIFT:
        sdk = _git_url(swift, SWIFT_GIT, "Swift")
    else:
        url = "https://codeload.github.com/modelscope/ms-swift/tar.gz/" + COMPAT["upstream_commit"]
        sdk = _archive_url(swift, SWIFT_ARCHIVE, url)
    requirements = ["ms-swift @ " + sdk]
    if backend == "jittor":
        if profile == "default":
            commit = COMPAT["framework_source_commit"]
            if PUBLIC["framework_source_commit"] != commit:
                raise ValueError("Framework archive lock differs")
            url = "https://codeload.github.com/King-Wood-Shen/jittor/tar.gz/" + commit
            uri = _archive_url(core, PUBLIC["archive_sha256"], url)
        else:
            uri = _git_url(core, CORE[profile], "Core")
        separator = "&" if "#" in uri else "#"
        requirements.extend(["jittor @ " + uri, "jittor-compat @ " + uri + separator + "subdirectory=compat"])
    elif profile in NATIVE_ONLY | {"npu-moe54", "npu-ocr451"}:
        requirements.append("deepspeed==0.19.7")
    for name, version in pins.items():
        if name == "ms-swift":
            continue
        if name == "vllm":
            if not vllm_wheel or not vllm_wheel.name.startswith("vllm-" + version + "-"):
                raise ValueError("Supply the matching vLLM wheel for the selected profile")
            requirement = "vllm @ " + _archive_url(vllm_wheel, VLLM_DIGESTS[version])
        elif name == "autoawq":
            requirement = "autoawq @ " + _git_url(autoawq, AUTOAWQ_GIT, "AutoAWQ")
        elif profile == "cpu-structbert-base3" and name in STRUCTBERT_WHEELS:
            wheel = f"{name}-{version}-cp311-cp311-manylinux_2_28_x86_64.whl".replace("+", "%2B")
            url = "https://download-r2.pytorch.org/whl/cpu/" + wheel
            requirement = name + " @ " + _archive_url(None, STRUCTBERT_WHEELS[name], url)
        else:
            requirement = name + EXTRAS.get(name, "") + "==" + version
        requirements.append(requirement)
    return requirements


def materialize(output, profile, backend, **sources):
    """Create a fresh external build root only after validating every input."""
    output = output.expanduser().resolve()
    if output.exists() or output.is_relative_to(ROOT):
        raise ValueError("Choose a new output directory outside this checkout")
    requirements = dependencies(profile, backend, **sources)
    version = DECLARATIONS["profile_version"](COMPAT["version"], profile)
    candidate = backend == "jittor"
    project = COMPAT["package"] if candidate else "ms-swift-native-recipe"
    packages = [COMPAT["module"]] if candidate else []
    build_requires = (["setuptools==84.2.1", "wheel==0.45.1"] if profile == "cpu-structbert-base3"
                      else ["setuptools>=80.9.0", "wheel"])
    spec = f'''[build-system]
requires = {json.dumps(build_requires)}
build-backend = "setuptools.build_meta"

[project]
name = "{project}"
version = "{version}"
requires-python = ">=3.10"
dependencies = {json.dumps(requirements, indent=2)}

[tool.setuptools]
packages = {json.dumps(packages)}
'''
    tomllib.loads(spec)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "project"
        stage.mkdir()
        if candidate:
            package = stage / PACKAGE.name
            package.mkdir()
            for path in sorted(PACKAGE.glob("*.py")):
                if path.is_symlink():
                    raise ValueError("Unexpected link in package sources")
                shutil.copyfile(path, package / path.name)
        (stage / "pyproject.toml").write_text(spec, encoding="utf-8")
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=AVAILABLE, required=True)
    parser.add_argument("--backend", choices=["jittor", "native"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("core", "swift", "autoawq", "vllm-wheel"):
        parser.add_argument("--" + name, type=Path)
    print(materialize(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
