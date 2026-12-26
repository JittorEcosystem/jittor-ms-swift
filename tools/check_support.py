"""Validate the unique support scope against real host evidence and source identity."""
import argparse
import hashlib
import json
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def runtime_inventory(root, package):
    inventory = {}
    for path in sorted((root/package).rglob('*')):
        if path.is_symlink():
            raise ValueError('Runtime inventory differs: symlink is not allowed')
        if not path.is_file():
            continue
        if path.parent.name == '__pycache__' and path.suffix == '.pyc':
            source = path.parent.parent / (path.name.split('.')[0] + '.py')
            if source.is_file():
                continue
        inventory[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return inventory

def _pending_source(root, result, result_bytes, current_runtime):
    path = root / "support/source-qualification.json"
    if not path.is_file():
        return None
    pending = json.loads(path.read_text())
    if pending.get("schema") != "jittor-ms-swift-source-qualification-v1" or pending.get("status") != "pending":
        raise ValueError("Invalid source qualification pending marker")
    if pending.get("historical_results_sha256") != hashlib.sha256(result_bytes).hexdigest():
        raise ValueError("Pending marker no longer binds the preserved historical results")
    archive = pending.get("historical_results_archive", {})
    archive_path = Path(archive.get("path", ""))
    if (not archive_path.is_file() or hashlib.sha256(archive_path.read_bytes()).hexdigest() != archive.get("sha256")
            or archive.get("sha256") != pending["historical_results_sha256"]):
        raise ValueError("Historical support results archive is missing or changed")
    if pending.get("historical_runtime_source_sha256") != result.get("runtime_source_sha256"):
        raise ValueError("Historical source inventory no longer matches historical results")
    if pending.get("current_runtime_source_sha256") != current_runtime:
        raise ValueError("Current package inventory differs from pending source identity")
    qualification = pending.get("current_source_qualification", {})
    if (qualification.get("status") != "pending" or type(qualification.get("verified_passes")) is not int
            or qualification.get("verified_passes") != 0 or qualification.get("current_attempt") is not None
            or qualification.get("zero_failures_claimed") is not False
            or pending.get("historical_evidence_reused_for_new_source") is not False):
        raise ValueError("Current source qualification must remain explicitly pending")
    attempt = pending.get("last_actual_attempt", {})
    attempt_path = Path(attempt.get("receipt_path", ""))
    stdout_path = Path(attempt.get("stdout_path", ""))
    if (attempt.get("status") != "failed" or attempt.get("actual_exit") != 1
            or not attempt_path.is_file()
            or hashlib.sha256(attempt_path.read_bytes()).hexdigest() != attempt.get("receipt_sha256")
            or not stdout_path.is_file()
            or hashlib.sha256(stdout_path.read_bytes()).hexdigest() != attempt.get("stdout_sha256")):
        raise ValueError("Latest actual failed host attempt is missing or changed")
    process = json.loads(attempt_path.read_bytes())
    process_stdout = process.get("stdout", {})
    if (process.get("schema") != "Native-RM-genuine-install-owned-subprocess-observation-v1"
            or process.get("actual_exit") != 1
            or process.get("natural_owned_tree_empty_before_cleanup") is not True
            or process.get("cleanup_signals") != []
            or process.get("remaining_owned_processes") != []
            or process.get("timed_out") is not False
            or process_stdout.get("path") != str(stdout_path)
            or process_stdout.get("sha256") != attempt.get("stdout_sha256")
            or process_stdout.get("bytes") != stdout_path.stat().st_size):
        raise ValueError("Failed process proof does not bind natural exit and stdout identity")
    match = re.search(
        r"(\d+) failed, (\d+) passed, (\d+) skipped(?:, (\d+) errors)? in ",
        stdout_path.read_text())
    summary = tuple(map(int, match.groups()[:3])) if match else None
    observed_errors = int(match.group(4)) if match and match.group(4) is not None else None
    if (summary != (attempt.get("failed"), attempt.get("passed"), attempt.get("skipped"))
            or observed_errors != attempt.get("errors")
            or type(attempt.get("failed")) is not int or attempt["failed"] <= 0
            or ("errors" in attempt and type(attempt["errors"]) is not int)):
        raise ValueError("Actual failed host stdout summary differs from its marker")
    return pending

def validate(root=ROOT):
    scope = json.loads((root / 'support/scope.json').read_text())
    result_path = root / 'support/results.json'
    result_bytes = result_path.read_bytes()
    result = json.loads(result_bytes)
    from support_matrix import validate as validate_runtime
    validate_runtime(scope, result, json.loads((root/'compatibility.json').read_text()))
    package = json.loads((root/'compatibility.json').read_text())['package'].replace('-', '_')
    current_runtime = runtime_inventory(root, package)
    pending = _pending_source(root, result, result_bytes, current_runtime)
    if pending is None:
        if current_runtime != result['runtime_source_sha256']:
            raise ValueError('Runtime inventory differs: changed, added or missing files')
    elif (pending.get('historical_results_sha256') != hashlib.sha256(result_bytes).hexdigest()
          or pending.get('historical_runtime_source_sha256') != result['runtime_source_sha256']):
        raise ValueError('Pending source bridge does not preserve the historical result identity')
    ids = [case['id'] for case in scope['cases']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate case ids')
    for case in scope['cases']:
        if set(case['backends']) != {'cpu', 'cuda', 'rocm', 'ascend'}:
            raise ValueError('All four device families must be explicit')
        if case['evidence'] != 'results.json' or not case['tests']:
            raise ValueError('Missing local evidence/tests')
        for path in case['tests']:
            if '..' in Path(path).parts or not path.startswith('tests/') or not (root/path).is_file():
                raise ValueError('Invalid local test path')
    if result['device_execution'] is not False or result['passed'] <= 0:
        raise ValueError('Expected preserved historical host evidence')
    presentation = {'tools/check_support.py', 'tools/support_matrix.py', 'tests/test_contracts.py'}
    if any(not (root/path).is_file() for path in presentation):
        raise ValueError('Public presentation source missing')
    pending_guards = {} if pending is None else pending.get('workflow_source_updates', {})
    used_updates = set()
    for group in ('runtime_source_sha256', 'test_fixture_sha256', 'workflow_tool_sha256'):
        for path, digest in result[group].items():
            if path in presentation:
                continue
            actual = hashlib.sha256((root/path).read_bytes()).hexdigest()
            if actual == digest:
                continue
            if group == 'runtime_source_sha256' and pending is not None:
                if pending['current_runtime_source_sha256'].get(path) != actual:
                    raise ValueError('Pending runtime source digest differs: '+path)
                continue
            update = pending_guards.get(path) if pending is not None and group == 'workflow_tool_sha256' else None
            if update != {'historical_sha256': digest, 'current_sha256': actual}:
                raise ValueError('Evidence source differs: '+path)
            used_updates.add(path)
    if pending is not None and used_updates != set(pending_guards):
        raise ValueError('Pending source bridge contains unneeded or unknown workflow guard updates')
    return len(ids)

def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    count = validate()
    pending_path = ROOT / 'support/source-qualification.json'
    if pending_path.is_file():
        pending = json.loads(pending_path.read_text())
        attempt = pending['last_actual_attempt']
        suffix = ', %d errors' % attempt['errors'] if 'errors' in attempt else ''
        print('Validated %d support rows against preserved history; current source qualification is PENDING; last source attempt FAILED (%d passed, %d failed, %d skipped%s)' % (
            count, attempt['passed'], attempt['failed'], attempt['skipped'], suffix))
    else:
        print('Validated %d support cases and their evidence' % count)
if __name__ == '__main__':
    main()
