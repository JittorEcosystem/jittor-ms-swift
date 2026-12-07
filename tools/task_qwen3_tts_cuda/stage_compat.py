"""Copy and patch the fingerprinted Jittor runtime package for the TTS recipe."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def verify(package, fingerprints, field):
    for name, expected in fingerprints.items():
        path = package / name
        if not path.is_file() or not path.resolve().is_relative_to(package):
            raise ValueError(f"Expected a package-owned file: {name}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected[field]:
            raise ValueError(f"Unexpected {field} for {name}: {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_site", type=Path)
    parser.add_argument("destination_site", type=Path)
    args = parser.parse_args()
    source = args.source_site.resolve()
    destination = args.destination_site.resolve()
    if destination.is_relative_to(source):
        raise ValueError("The staged site must be outside the source site")
    resources = Path(__file__).resolve().parent
    fingerprints = json.loads((resources / "source-fingerprints.json").read_text())
    verify((source / "jittor").resolve(), fingerprints, "original_sha256")
    shutil.copytree(source, destination, symlinks=True)
    package = destination / "jittor"
    if package.resolve() != package:
        raise ValueError("The staged jittor directory must not be a symlink")
    verify(package, fingerprints, "original_sha256")
    patch = resources / "qwen3-tts-candidate.patch"
    subprocess.run(["git", "apply", "--unidiff-zero", "--check", str(patch)], cwd=package, check=True)
    subprocess.run(["git", "apply", "--unidiff-zero", str(patch)], cwd=package, check=True)
    verify(package, fingerprints, "patched_sha256")


if __name__ == "__main__":
    main()
