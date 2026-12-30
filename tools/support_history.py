"""Keep the archived host attempt separate from the pending package source."""

import hashlib
import json
from pathlib import Path
import re

from evidence_io import canonical_json, unchanged_file


LEGACY = "jittor-ms-swift-source-qualification-v1"
REVIEWED = "jittor-ms-swift-source-qualification-v2"
# Independent readback of the three originals. The review binds the old failed
# attempt, paths relative to the controlled directory, and the old host counts.
# No current-source field participates in this historical identity.
_REVIEW_SHA256 = "49eb3b783a4ab30822e40161154c8d1a79d2a0a5e871e97d893617c9d4651df3"
# The public copy replaces three host paths with their SHA-256 digests.
# The original archive is still bound by the independent review above.
_PUBLIC_RESULTS_SHA256 = "b9b9eaee396a74d3e4d28ebd09c3822665de422cfafffccb9907c20b3db89202"
_PROCESS = {
    "schema": "Native-RM-genuine-install-owned-subprocess-observation-v1",
    "natural_owned_tree_empty_before_cleanup": True,
    "cleanup_signals": [],
    "remaining_owned_processes": [],
    "timed_out": False,
}
_ARCHIVE = "historical-support-results-7dd.json"
_PROCESS_FILE = "host-pytest/actual-process.json"
_STDOUT = "host-pytest/stdout"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _controlled_bytes(directory, relative, recorded):
    if directory is None:  # Only v1 reads the original recorded locations.
        path = Path(recorded)
    else:
        base = Path(directory).resolve()
        path = base / relative
    if not path.is_file():
        raise ValueError("Missing controlled evidence: " + relative)
    with unchanged_file(path, "Controlled evidence changed during reading") as (_, bound):
        if path.is_symlink() or (directory is not None and bound != path):
            raise ValueError("Controlled evidence must be a regular file inside the supplied directory")
        return path.read_bytes()


def _verify_process(receipt, stdout, attempt, reviewed):
    process = json.loads(receipt)
    observation = {name: process.get(name) for name in _PROCESS}
    recorded = process.get("stdout", {})
    path = recorded.get("path")
    if reviewed:
        path_matches = isinstance(path, str) and _sha(path.encode()) == attempt["stdout_path_sha256"]
    else:
        path_matches = path == attempt.get("stdout_path")
    if (canonical_json(observation) != canonical_json(_PROCESS)
            or type(process.get("actual_exit")) is not int or process["actual_exit"] != 1
            or not path_matches or recorded.get("sha256") != attempt["stdout_sha256"]
            or recorded.get("bytes") != len(stdout)):
        raise ValueError("Failed process proof does not bind natural exit and stdout identity")
    matches = re.findall(
        r"(\d+) failed, (\d+) passed, (\d+) skipped(?:, (\d+) errors)? in ",
        stdout.decode("utf-8"))
    if len(matches) != 1:
        raise ValueError("Expected one failed host stdout summary")
    counts = {name: int(value) for name, value in zip(
        ("failed", "passed", "skipped", "errors"), matches[0]) if value}
    if (not counts["failed"] or any(type(attempt.get(k)) is not int or attempt[k] != v
                                    for k, v in counts.items())
            or ("errors" in counts) != ("errors" in attempt)):
        raise ValueError("Actual failed host stdout summary differs from its marker")


def matches_results(marker, results_bytes):
    """Bind a public projection separately from its controlled original."""
    archive_sha = marker.get("historical_results_archive", {}).get("sha256")
    if marker.get("historical_results_sha256") != archive_sha:
        return False
    if marker.get("schema") == REVIEWED and "public_results_sha256" in marker:
        return marker["public_results_sha256"] == _PUBLIC_RESULTS_SHA256 == _sha(results_bytes)
    return archive_sha == _sha(results_bytes)


def verify_history(marker, results_bytes, *, directory=None, require_originals=False):
    """Validate v1 from originals or v2 from the pinned review, with explicit full readback."""
    archive = marker.get("historical_results_archive", {})
    attempt = marker.get("last_actual_attempt", {})
    reviewed = marker.get("schema") == REVIEWED
    if not reviewed and marker.get("schema") != LEGACY:
        raise ValueError("Unsupported historical source marker")
    if not matches_results(marker, results_bytes):
        raise ValueError("Pending marker no longer binds the preserved historical results")
    if reviewed:
        fields = ("historical_results_archive", "historical_host_summary", "last_actual_attempt")
        public = {key: marker.get(key) for key in fields}
        if (_sha(canonical_json(public).encode()) != _REVIEW_SHA256
                or attempt.get("process") != _PROCESS):
            raise ValueError("Historical review identity changed")
        if directory is None:
            if require_originals:
                raise ValueError("Original verification needs a controlled evidence directory")
            return
    # An explicit directory always requires all original files, even for a
    # known review. Legacy markers have no independent public review.
    original = _controlled_bytes(directory, _ARCHIVE, archive.get("path", ""))
    if (_sha(original) != archive["sha256"]
            or (reviewed and len(original) != archive["bytes"])):
        raise ValueError("Historical support results archive is missing or changed in controlled evidence")
    receipt = _controlled_bytes(directory, _PROCESS_FILE, attempt.get("receipt_path", ""))
    stdout = _controlled_bytes(directory, _STDOUT, attempt.get("stdout_path", ""))
    if (attempt.get("status") != "failed" or type(attempt.get("actual_exit")) is not int
            or attempt["actual_exit"] != 1 or _sha(receipt) != attempt.get("receipt_sha256")
            or _sha(stdout) != attempt.get("stdout_sha256")
            or (reviewed and (len(receipt) != attempt["receipt_bytes"] or len(stdout) != attempt["stdout_bytes"]))):
        raise ValueError("Latest actual failed host attempt is missing or changed")
    _verify_process(receipt, stdout, attempt, reviewed)
