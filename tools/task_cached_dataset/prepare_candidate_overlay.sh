#!/usr/bin/env bash
set -euo pipefail

STATE=/home/xinshen/_state/jittor-ms-swift-cuda-20261102
TASK="$STATE/tasks/CUDA-19"
PYTHON="$STATE/envs/formal-candidate/bin/python"
SOURCE_REPO="$STATE/source-audit/CUDA-16/c16-final-vcs-bare"
PIN=0a23c2410cf3571e15200466b4caf4019f90d8cf
OVERLAY_ROOT="$TASK/envs/formal-candidate-0a23"
SITE="$OVERLAY_ROOT/lib/python3.11/site-packages"

mkdir -p "$SITE"
"$PYTHON" -m pip install \
  --disable-pip-version-check --no-deps --no-build-isolation --upgrade \
  --target "$SITE" \
  "git+file://$SOURCE_REPO@$PIN" \
  "git+file://$SOURCE_REPO@$PIN#subdirectory=compat"
mkdir -p "$OVERLAY_ROOT/lib/bin"
if [[ -d "$SITE/bin" ]]; then
  cp -a "$SITE/bin/." "$OVERLAY_ROOT/lib/bin/"
fi

export PYTHONPATH="$SITE:$STATE/envs/formal-candidate/lib/python3.11/site-packages"
"$PYTHON" - "$OVERLAY_ROOT/identity.json" "$PIN" <<'PY'
import base64
import hashlib
import importlib.metadata as metadata
import json
import pathlib
import sys

receipt_path = pathlib.Path(sys.argv[1])
pin = sys.argv[2]
receipt = {"expected_vcs_commit": pin, "distributions": {}}
for name in ("jittor", "jittor-compat"):
    dist = metadata.distribution(name)
    direct_url = json.loads(dist.read_text("direct_url.json"))
    commit = direct_url.get("vcs_info", {}).get("commit_id")
    if commit != pin:
        raise SystemExit(f"{name} direct_url commit {commit!r} != {pin}")
    checked, unhashed, mismatches = 0, 0, []
    for entry in dist.files or ():
        if entry.hash is None:
            unhashed += 1
            continue
        target = pathlib.Path(dist.locate_file(entry))
        try:
            actual = base64.urlsafe_b64encode(
                hashlib.new(entry.hash.mode, target.read_bytes()).digest()).decode().rstrip("=")
        except OSError as exc:
            mismatches.append({"path": str(entry), "error": str(exc)})
            continue
        checked += 1
        if actual != entry.hash.value:
            mismatches.append({"path": str(entry), "expected": entry.hash.value, "actual": actual})
    if mismatches:
        raise SystemExit(f"{name} RECORD mismatch: {mismatches[:3]}")
    receipt["distributions"][name] = {
        "version": dist.version,
        "direct_url": direct_url,
        "record_files_verified": checked,
        "record_entries_without_hash": unhashed,
        "record_mismatches": 0,
    }
receipt_path.parent.mkdir(parents=True, exist_ok=True)
receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print(json.dumps(receipt, sort_keys=True))
PY
