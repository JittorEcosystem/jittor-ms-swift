#!/usr/bin/env python3
"""Offline full-file verification for CUDA-24 installed VCS distributions."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path


EXPECTED = {
    "jittor-2.0.2.dist-info": "fa124604ffbca11ec2236b647d0725621d5b1298",
    "jittor_compat-2.0.2.dist-info": "f82913e38fbf0487e64a898449a75e1021e520c4",
    "jittor_torch-2.0.1.dist-info": "344749b472e7a2465578e0c96fcdbce68da6f3e1",
}


def record_digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return base64.urlsafe_b64encode(h.digest()).decode().rstrip("=")


def verify(site, dist_info, expected_commit):
    info = site / dist_info
    record = info / "RECORD"
    receipt = json.loads((info / "direct_url.json").read_text())
    actual_commit = receipt.get("vcs_info", {}).get("commit_id")
    errors = []
    if actual_commit != expected_commit:
        errors.append(f"direct_url commit {actual_commit!r} != {expected_commit}")

    env_root = site.parents[2]
    hashed = 0
    unhashed = []
    total = 0
    with record.open(newline="") as stream:
        rows = list(csv.reader(stream))
    for row in rows:
        if len(row) != 3:
            raise ValueError(f"{dist_info}: malformed RECORD row {row!r}")
        relpath, hash_field, size = row
        total += 1
        path = (site / relpath).resolve()
        if env_root not in path.parents and path != env_root:
            errors.append(f"RECORD path escapes env: {relpath}")
            continue
        if not hash_field:
            if relpath != f"{dist_info}/RECORD" and "__pycache__" not in Path(relpath).parts:
                errors.append(f"unexplained unhashed RECORD entry: {relpath}")
            unhashed.append(relpath)
            continue
        if not path.is_file():
            errors.append(f"RECORD file missing: {relpath}")
            continue
        try:
            algorithm, encoded = hash_field.split("=", 1)
            actual = record_digest(path, algorithm)
        except (ValueError, TypeError) as exc:
            errors.append(f"invalid hash entry {relpath}: {exc}")
            continue
        if actual != encoded:
            errors.append(f"hash mismatch: {relpath}")
            continue
        if size and path.stat().st_size != int(size):
            errors.append(f"size mismatch: {relpath}")
            continue
        hashed += 1

    return {
        "distribution": dist_info.removesuffix(".dist-info"),
        "direct_url": receipt,
        "record_path": str(record),
        "record_sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
        "record_entries": total,
        "hashed_entries_verified": hashed,
        "allowed_unhashed_entries": unhashed,
        "errors": errors,
        "status": "passed" if not errors else "failed",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("site_packages", type=Path)
    parser.add_argument("downstream_overlay", type=Path)
    parser.add_argument("downstream_commit")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    site = args.site_packages.resolve()
    overlay = args.downstream_overlay.resolve()
    distributions = [verify(site, name, commit) for name, commit in EXPECTED.items()]
    receipt = json.loads((overlay / "jittor_ms_swift-2.0.0.dev1.dist-info" /
                          "direct_url.json").read_text())
    downstream_record = verify(
        overlay,
        "jittor_ms_swift-2.0.0.dev1.dist-info",
        args.downstream_commit,
    )
    distributions.append(downstream_record)
    result = {
        "status": "passed" if all(x["status"] == "passed" for x in distributions) else "issues_found",
        "scope": "every hashed file and size in the installed core, compat, torch shim, and downstream VCS RECORDs",
        "distributions": distributions,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
