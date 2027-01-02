"""Negative controls for the source-only pending acceptance bridge."""
import hashlib
import json

import pytest
import check_support


def _pending_fixture(tmp_path, errors=None):
    root = tmp_path
    support = root / "support"
    support.mkdir()
    results_bytes = b'{"runtime_source_sha256":{}}'
    result = {"runtime_source_sha256": {}}
    archive = root / "historical-results.json"
    archive.write_bytes(results_bytes)

    stdout = root / "pytest.stdout"
    suffix = b", 57 errors" if errors is not None else b""
    stdout_bytes = b"3 failed, 920 passed, 13 skipped" + suffix + b" in 97.45s"
    stdout.write_bytes(stdout_bytes)
    process = {
        "schema": "Native-RM-genuine-install-owned-subprocess-observation-v1",
        "actual_exit": 1,
        "natural_owned_tree_empty_before_cleanup": True,
        "cleanup_signals": [],
        "remaining_owned_processes": [],
        "timed_out": False,
        "stdout": {
            "path": str(stdout),
            "sha256": hashlib.sha256(stdout_bytes).hexdigest(),
            "bytes": len(stdout_bytes),
        },
    }
    process_path = root / "actual-process.json"
    process_path.write_text(json.dumps(process))
    process_bytes = process_path.read_bytes()

    pending = {
        "schema": "jittor-ms-swift-source-qualification-v1",
        "status": "pending",
        "historical_results_sha256": hashlib.sha256(results_bytes).hexdigest(),
        "historical_results_archive": {
            "path": str(archive),
            "sha256": hashlib.sha256(results_bytes).hexdigest(),
        },
        "historical_runtime_source_sha256": {},
        "current_runtime_source_sha256": {},
        "current_source_qualification": {
            "status": "pending",
            "verified_passes": 0,
            "current_attempt": None,
            "zero_failures_claimed": False,
        },
        "historical_evidence_reused_for_new_source": False,
        "last_actual_attempt": {
            "status": "failed",
            "actual_exit": 1,
            "passed": 920,
            "failed": 3,
            "skipped": 13,
            **({"errors": errors} if errors is not None else {}),
            "receipt_path": str(process_path),
            "receipt_sha256": hashlib.sha256(process_bytes).hexdigest(),
            "stdout_path": str(stdout),
            "stdout_sha256": hashlib.sha256(stdout_bytes).hexdigest(),
        },
        "workflow_source_updates": {},
    }
    (support / "source-qualification.json").write_text(json.dumps(pending))
    return root, result, results_bytes, pending, process_path, stdout


def _validate(root, result, results_bytes):
    return check_support._pending_source(root, result, results_bytes, {})


def test_pending_bridge_accepts_only_explicit_pending_fixture(tmp_path):
    root, result, results_bytes, _, _, _ = _pending_fixture(tmp_path)
    assert _validate(root, result, results_bytes)["status"] == "pending"


def test_pending_bridge_binds_optional_pytest_error_count(tmp_path):
    root, result, results_bytes, pending, _, _ = _pending_fixture(tmp_path, errors=57)
    assert _validate(root, result, results_bytes)["last_actual_attempt"]["errors"] == 57
    pending["last_actual_attempt"]["errors"] = 56
    (root / "support/source-qualification.json").write_text(json.dumps(pending))
    with pytest.raises(ValueError, match="summary"):
        _validate(root, result, results_bytes)


def test_pending_bridge_rejects_changed_historical_archive(tmp_path):
    root, result, results_bytes, pending, _, _ = _pending_fixture(tmp_path)
    archive = tmp_path / "historical-results.json"
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="archive"):
        _validate(root, result, results_bytes)


def test_pending_bridge_rejects_actual_process_exit_rewrite(tmp_path):
    root, result, results_bytes, pending, process_path, _ = _pending_fixture(tmp_path)
    process = json.loads(process_path.read_text())
    process["actual_exit"] = 0
    process_path.write_text(json.dumps(process))
    pending["last_actual_attempt"]["receipt_sha256"] = hashlib.sha256(process_path.read_bytes()).hexdigest()
    (root / "support/source-qualification.json").write_text(json.dumps(pending))
    with pytest.raises(ValueError, match="natural exit"):
        _validate(root, result, results_bytes)


def test_pending_bridge_rejects_rewritten_stdout_summary(tmp_path):
    root, result, results_bytes, pending, process_path, stdout = _pending_fixture(tmp_path)
    stdout.write_text("0 failed, 920 passed, 13 skipped in 97.45s")
    pending["last_actual_attempt"]["stdout_sha256"] = hashlib.sha256(stdout.read_bytes()).hexdigest()
    process = json.loads(process_path.read_text())
    process["stdout"]["sha256"] = pending["last_actual_attempt"]["stdout_sha256"]
    process["stdout"]["bytes"] = stdout.stat().st_size
    process_path.write_text(json.dumps(process))
    pending["last_actual_attempt"]["receipt_sha256"] = hashlib.sha256(process_path.read_bytes()).hexdigest()
    (root / "support/source-qualification.json").write_text(json.dumps(pending))
    with pytest.raises(ValueError, match="summary"):
        _validate(root, result, results_bytes)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("current_source_qualification", "verified_passes", 1),
        ("current_source_qualification", "zero_failures_claimed", True),
        ("top", "historical_evidence_reused_for_new_source", True),
    ],
)
def test_pending_bridge_rejects_new_pass_or_transferred_history(tmp_path, section, field, value):
    root, result, results_bytes, pending, _, _ = _pending_fixture(tmp_path)
    target = pending if section == "top" else pending[section]
    target[field] = value
    (root / "support/source-qualification.json").write_text(json.dumps(pending))
    with pytest.raises(ValueError, match="qualification"):
        _validate(root, result, results_bytes)


@pytest.mark.parametrize("relative", [
    "historical-support-results-7dd.json", "host-pytest/actual-process.json", "host-pytest/stdout",
])
def test_controlled_directory_requires_all_original_bytes(tmp_path, relative):
    root, result, payload, _, process, stdout = _pending_fixture(tmp_path)
    mirror = tmp_path / "controlled"
    (mirror / "host-pytest").mkdir(parents=True)
    (root / "historical-results.json").rename(mirror / "historical-support-results-7dd.json")
    process.rename(mirror / "host-pytest/actual-process.json")
    stdout.rename(mirror / "host-pytest/stdout")
    verify = check_support._pending_source
    assert verify(root, result, payload, {}, evidence_root=mirror)["status"] == "pending"
    with pytest.raises(ValueError):
        verify(root, result, payload, {})
    target = mirror / relative
    original = target.read_bytes()
    target.write_bytes(original + b" ")
    with pytest.raises(ValueError):
        verify(root, result, payload, {}, evidence_root=mirror)
    external = tmp_path / "external"
    external.write_bytes(original)
    target.unlink()
    with pytest.raises(ValueError):
        verify(root, result, payload, {}, evidence_root=mirror)
    try:
        target.symlink_to(external)
    except OSError:
        return  # Some Windows users lack permission to create a symbolic link.
    with pytest.raises(ValueError, match="Controlled evidence"):
        verify(root, result, payload, {}, evidence_root=mirror)


@pytest.mark.parametrize("part,field", [
    ("historical_results_archive", "path"),
    ("historical_results_archive", "bytes"),
    ("historical_host_summary", "passed"),
    ("last_actual_attempt", "receipt_sha256"),
    ("last_actual_attempt", "stdout_path_sha256"),
    ("last_actual_attempt", "failed"),
    ("last_actual_attempt", "errors"),
    ("last_actual_attempt", "process"),
])
def test_public_review_binds_original_values_and_types(part, field):
    root = check_support.ROOT / "support"
    marker = json.loads((root / "source-qualification.json").read_bytes())
    original = (root / "results.json").read_bytes()
    value = marker[part][field]
    if isinstance(value, dict):
        value["timed_out"] = 0  # bool and int compare equal in Python.
    else:
        marker[part][field] = str(value) if type(value) is int else "changed"
    with pytest.raises(ValueError, match="Historical review"):
        check_support.verify_history(marker, original)


def test_public_history_redacts_locations_and_rejects_a_rehashed_edit():
    root = check_support.ROOT / "support"
    marker = json.loads((root / "source-qualification.json").read_bytes())
    public = (root / "results.json").read_bytes()
    updates = json.loads(public)["runtime_source_inventory_updates"]
    records = [entry[key] for entry in updates
               for key in ("prior_results_original", "host_contract_first_actual_result") if key in entry]
    assert len(records) == 3
    assert all("path" not in item and len(item["path_sha256"]) == 64 for item in records)
    assert marker["historical_results_sha256"] != marker["public_results_sha256"]
    changed = public + b" "
    marker["public_results_sha256"] = hashlib.sha256(changed).hexdigest()
    with pytest.raises(ValueError, match="preserved historical results"):
        check_support.verify_history(marker, changed)


def test_a_public_review_cannot_satisfy_an_originals_request(tmp_path, monkeypatch):
    root = check_support.ROOT / "support"
    marker = json.loads((root / "source-qualification.json").read_bytes())
    original = (root / "results.json").read_bytes()
    check_support.verify_history(marker, original)
    with pytest.raises(ValueError, match="controlled evidence directory"):
        check_support.verify_history(marker, original, require_originals=True)
    (tmp_path / "historical-support-results-7dd.json").write_bytes(original)
    with pytest.raises(ValueError, match="controlled evidence"):
        check_support.verify_history(marker, original, directory=tmp_path)
    monkeypatch.setenv("JITTOR_MS_SWIFT_EVIDENCE_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="controlled evidence"):
        check_support.validate()


def test_public_and_strict_commands_have_distinct_outcomes(monkeypatch, capsys):
    monkeypatch.delenv("JITTOR_MS_SWIFT_EVIDENCE_ROOT", raising=False)
    monkeypatch.setattr("sys.argv", ["check_support.py"])
    check_support.main()
    public = capsys.readouterr().out
    assert "originals were not opened" in public
    assert "PENDING" in public and "FAILED" in public
    monkeypatch.setattr("sys.argv", ["check_support.py", "--require-originals"])
    with pytest.raises(ValueError, match="controlled evidence directory"):
        check_support.main()


@pytest.mark.parametrize("role", ["archive", "receipt", "stdout"])
def test_originals_cannot_be_replaced_even_with_identical_bytes(tmp_path, monkeypatch, role):
    root, result, data, _, process, stdout = _pending_fixture(tmp_path)
    target = {"archive": root / "historical-results.json", "receipt": process, "stdout": stdout}[role]
    other = root / "replacement"
    other.write_bytes(target.read_bytes())
    read_bytes = type(target).read_bytes

    def switch(path):
        payload = read_bytes(path)
        if path == target:
            other.replace(path)
        return payload

    monkeypatch.setattr(type(target), "read_bytes", switch)
    with pytest.raises(ValueError, match="changed during reading"):
        _validate(root, result, data)
