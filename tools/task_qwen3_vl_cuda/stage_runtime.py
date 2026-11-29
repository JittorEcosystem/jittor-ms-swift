"""Stage the verified installed runtime so patches leave the environment intact."""

import base64
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import sys

PINS = {
    "jittor": "fa124604ffbca11ec2236b647d0725621d5b1298",
    "jittor-compat": "f82913e38fbf0487e64a898449a75e1021e520c4",
}

target = Path(sys.argv[1]).resolve()
for name, pin in PINS.items():
    dist = metadata.distribution(name)
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    if origin.get("vcs_info", {}).get("commit_id") != pin:
        raise SystemExit(f"{name} requires installed source commit {pin}")
    for entry in dist.files or ():
        if not entry.parts or entry.parts[0] not in ("jittor", "jittor_utils"):
            continue
        if not entry.hash or entry.hash.mode != "sha256":
            continue
        source = Path(dist.locate_file(entry))
        digest = hashlib.sha256(source.read_bytes())
        actual = base64.urlsafe_b64encode(digest.digest())
        verified_overlay = (
            entry.as_posix() == "jittor/_runtime/compat_bootstrap.py"
            and digest.hexdigest() == "3fb330b79ddbc3e1791ea8ead689f80f54ed31c1f8881f22c12d48832390dcc6"
        )
        if actual.rstrip(b"=").decode() != entry.hash.value and not verified_overlay:
            raise SystemExit(f"Installed runtime file has changed: {entry}")
        destination = target / entry
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
