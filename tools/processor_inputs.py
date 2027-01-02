"""Read-only processor preparation receipts; no SDK/framework imports or downloads.

The envelope is observer-derived. Reviewed profiles pin retained original job
artifacts, not self-reported success labels. No preparation record is rewritten.
"""

import argparse
import json
from pathlib import Path, PurePosixPath
import re

from evidence_io import payload_sha256 as _digest

ROOT = Path(__file__).resolve().parents[1]
PROFILE_LOCK = ROOT / 'support/processor-input-profiles.json'
KIND = 'processor-only-v1'
ENVELOPE_KIND = 'observer-derived-processor-only-v1'
_ARTIFACTS = {
    'progress',
    'completion',
    'installation_before',
    'installation_after',
    'generator',
    'terminal',
    'submission',
    'batch',
}


def _require(condition, message):
    if not condition:
        raise ValueError('Processor input receipt: ' + message)


def _profile(name):
    from asset_access import _json_file

    lock_sha, lock = _json_file(PROFILE_LOCK)
    _require(type(lock.get('schema_version')) is int and lock['schema_version'] == 1, 'invalid profile lock')
    profile = lock.get('profiles', {}).get(name)
    _require(
        type(profile) is dict and profile.get('format') == 'swift-safe-snapshot-download-v23',
        'unknown profile or producer format',
    )
    _require(set(profile['artifacts_sha256']) == _ARTIFACTS, 'incomplete original artifact profile')
    return profile, lock_sha


def _read_artifacts(envelope, profile):
    from asset_access import _external, _json_file, _file

    refs = envelope.get('artifacts', {})
    _require(type(refs) is dict and set(refs) == _ARTIFACTS, 'missing original preparation artifacts')
    documents = {}
    bindings = {}
    for name in sorted(_ARTIFACTS):
        ref = refs[name]
        _require(
            type(ref) is dict and set(ref) == {'path', 'sha256'} and Path(ref['path']).is_absolute(),
            'invalid artifact reference',
        )
        path = _external(ref['path'])
        if name in ('generator', 'batch'):
            digest = _file(path)['sha256']
            value = None
        else:
            digest, value = _json_file(path)
        _require(
            digest == ref['sha256'] == profile['artifacts_sha256'][name],
            'original artifact or declared hash differs',
        )
        bindings[name] = {'path': str(path), 'sha256': digest}
        documents[name] = value
    return documents, bindings


def _installation_and_source(documents, profile):
    before, after = documents['installation_before'], documents['installation_after']
    versions = profile['installation_versions']
    _require(
        type(before) is dict and before == after and set(before) == set(versions),
        'preparation installation changed or is incomplete',
    )
    from runtime_context import _path_installation_identity
    from importlib.metadata import PathDistribution

    for name, version in versions.items():
        value = before[name]
        if version is None:
            _require(value is None, 'unexpected preparation distribution')
            continue
        _require(
            type(value) is dict and value.get('version') == version and value.get('distribution_candidates'),
            'preparation version or physical metadata is missing',
        )
        for candidate in value['distribution_candidates']:
            directory = Path(candidate['metadata_directory']['path'])
            _require(
                directory.is_absolute()
                and _path_installation_identity(name, PathDistribution(directory)) == candidate,
                'retained preparation installation metadata differs',
            )
        _require(
            dict(
                value['distribution_candidates'][0],
                metadata_discovery=value.get('metadata_discovery'),
                distribution_candidates=value['distribution_candidates'],
            )
            == value,
            'inconsistent selected installation',
        )
    _require(versions.get('trl') == '0.26.2', 'unsupported TRL preparation version')
    import upstream_inventory as upstream

    _require(upstream.check()['commit'] == profile['upstream_commit'], 'upstream source pin differs')
    expected = upstream.expected_payload()
    complete = documents['completion']
    _require(
        len(expected) == profile['upstream_files'] and complete.get('upstream_source_sha256') == expected,
        'retained Swift source map differs from the pinned complete payload',
    )
    sdk = profile['sdk_source']
    _require(expected.get(sdk) == profile['sdk_source_sha256'], 'SDK helper source identity differs')
    source = Path(before['ms-swift']['installation_root']['resolved_path']) / 'swift'
    _require(
        upstream.inventory(source, ignore_bytecode=True) == expected,
        'retained installed Swift source differs',
    )
    return {
        'upstream_commit': profile['upstream_commit'],
        'source_map_sha256': _digest(expected),
        'source_files': len(expected),
        'sdk_helper': profile['sdk_helper'],
        'sdk_source': sdk,
        'sdk_source_sha256': expected[sdk],
        'history_limit': profile['source_history_limit'],
    }


def _models(documents, profile):
    progress, done = documents['progress'], documents['completion']
    _require(
        type(progress) is dict and progress.get('device_support_granted') is False,
        'invalid processor progress scope',
    )
    rows = progress.get('models')
    _require(
        type(rows) is list
        and [row.get('model') for row in rows] == profile['models']
        and len(set(profile['models'])) == len(rows),
        'model list differs or is incomplete',
    )
    _require(
        done.get('status') == 'passed'
        and done.get('installation_unchanged') is True
        and done.get('upstream_source_unchanged') is True
        and done.get('policy_events') == []
        and done.get('source') == profile['source_commit']
        and done.get('method') == profile['method']
        and type(done.get('model_count')) is int
        and done['model_count'] == len(rows),
        'preparation did not complete cleanly',
    )
    total_bytes = 0
    total_files = 0
    table = []
    snapshots = set()
    for row in rows:
        _require(
            row.get('status') == 'downloaded'
            and row.get('download_model') is False
            and row.get('candidate_device_support') is False
            and row.get('requested_revision') is None
            and row.get('source') == profile['source_commit']
            and row.get('sdk_api') == profile['sdk_api']
            and row.get('started_at')
            and row.get('finished_at'),
            'model preparation identity or status differs',
        )
        snapshot = Path(row.get('snapshot_path', ''))
        _require(
            snapshot.is_absolute()
            and snapshot.resolve(strict=True) == snapshot
            and not snapshot.is_symlink()
            and snapshot.is_dir()
            and snapshot not in snapshots,
            'invalid or duplicate model snapshot path',
        )
        snapshots.add(snapshot)
        files = row.get('files')
        _require(type(files) is dict and files, 'missing complete model inventory')
        for name, value in files.items():
            path = PurePosixPath(name)
            _require(
                type(name) is str
                and path.as_posix() == name
                and not path.is_absolute()
                and '..' not in path.parts
                and '\\' not in name
                and ':' not in name,
                'invalid model payload path',
            )
            _require(
                path.suffix.lower() not in ('.bin', '.safetensors') and not _bookkeeping(path),
                'weights or unreviewed bookkeeping in immutable producer inventory',
            )
            _require(
                type(value) is dict
                and set(value) == {'bytes', 'sha256'}
                and type(value['bytes']) is int
                and value['bytes'] >= 0
                and type(value['sha256']) is str
                and re.fullmatch('[0-9a-f]{64}', value['sha256']),
                'invalid payload identity',
            )
            total_bytes += value['bytes']
            total_files += 1
        _require(
            profile.get('model_payloads', {}).get(row['model'])
            == {'files': len(files), 'bytes': sum(value['bytes'] for value in files.values())},
            'per-model payload count or capacity differs',
        )
        table.append({'model': row['model'], 'snapshot_path': str(snapshot), 'files': files})
    _require(
        total_files == profile['payload_files'] and total_bytes == profile['payload_bytes'],
        'payload count or capacity differs',
    )
    return table


def _bookkeeping(path):
    return path.name in ('.msc', '.mvn') or path.suffix == '.lock'


def _verify_lifecycle(documents, profile, bindings):
    terminal, submission = documents['terminal'], documents['submission']
    job = profile['job']
    _require(
        type(job) is int
        and type(terminal.get('job')) is int
        and terminal['job'] == job
        and terminal.get('state') == 'COMPLETED'
        and type(terminal.get('query_exit_code')) is int
        and terminal['query_exit_code'] == 0,
        'missing successful scheduler terminal evidence',
    )
    response = terminal.get('actual_scheduler_response', '')
    _require(
        re.search(r'\bJobId=' + str(job) + r'\b', response)
        and 'JobState=COMPLETED' in response
        and re.search(r'\bExitCode=0:0\b', response),
        'scheduler response contradicts completion',
    )
    _require(
        type(submission.get('job')) is int
        and submission['job'] == job
        and submission.get('actual_sbatch_response', '').split(';')[0] == str(job)
        and submission.get('batch_sha256') == bindings['batch']['sha256']
        and Path(submission.get('batch_copy', '')).resolve() == Path(bindings['batch']['path']),
        'submission/batch provenance differs',
    )


def _evidence(envelope):
    _require(
        type(envelope) is dict
        and type(envelope.get('schema_version')) is int
        and envelope['schema_version'] == 1
        and envelope.get('kind') == ENVELOPE_KIND,
        'unknown processor envelope kind/schema',
    )
    profile, lock_sha = _profile(envelope.get('profile_id'))
    documents, bindings = _read_artifacts(envelope, profile)
    _verify_lifecycle(documents, profile, bindings)
    source = _installation_and_source(documents, profile)
    models = _models(documents, profile)
    _require(
        envelope.get('models') == profile['models']
        and envelope.get('payload_manifest_sha256') == _digest(models),
        'envelope model list or payload digest differs',
    )
    return profile, lock_sha, bindings, source, models


def validate(item, roots, cache_files, immutable_files):
    from asset_access import _external, _json_file

    receipt = _external(item['path'])
    digest, envelope = _json_file(receipt)
    _require(digest == item.get('sha256'), 'processor envelope hash differs')
    profile, lock_sha, bindings, source, models = _evidence(envelope)
    immutable = {}
    for entry in immutable_files:
        path = (roots[entry['root']] / entry['path']).resolve(strict=True)
        _require(path not in immutable, 'duplicate immutable payload path')
        immutable[path] = {'bytes': entry['bytes'], 'sha256': entry['sha256']}
    for model in models:
        snapshot = Path(model['snapshot_path'])
        expected_paths = set(model['files'])
        actual_paths = set()
        for path in snapshot.rglob('*'):
            _require(not path.is_symlink(), 'linked processor payload is not supported by this profile')
            if not path.is_file():
                continue
            relative = path.relative_to(snapshot).as_posix()
            if not _bookkeeping(PurePosixPath(relative)):
                actual_paths.add(relative)
        _require(actual_paths == expected_paths, 'model inventory is missing or has unknown payloads')
        for name, expected in model['files'].items():
            path = snapshot / name
            matches = [
                cache_files[str(index) + '/' + path.relative_to(root).as_posix()]
                for index, root in enumerate(roots)
                if path.is_relative_to(root)
            ]
            _require(
                len(matches) == 1
                and {key: matches[0][key] for key in ('bytes', 'sha256')} == expected
                and immutable.get(path) == expected,
                'payload is changed, outside declared cache roots or not fully immutable',
            )
    return {
        'kind': KIND,
        'path': str(receipt),
        'sha256': digest,
        'profile_id': envelope['profile_id'],
        'profile_lock_sha256': lock_sha,
        'original_artifacts': bindings,
        'source_commit': profile['source_commit'],
        'sdk_identity': source,
        'models': profile['models'],
        'payload_manifest_sha256': envelope['payload_manifest_sha256'],
        'payload_files': profile['payload_files'],
        'payload_bytes': profile['payload_bytes'],
        'live_inputs': profile['live_inputs'],
        'remote_content_immutability_proven': False,
        'device_support_granted': False,
    }


def create_envelope(profile_id, artifacts, output):
    """New external envelope over retained originals; no old evidence is written."""
    from asset_access import _external, _file

    profile, _ = _profile(profile_id)
    _require(set(artifacts) == _ARTIFACTS, 'all eight original artifacts are required')
    refs = {}
    for name, value in artifacts.items():
        path = _external(value)
        refs[name] = {'path': str(path), 'sha256': _file(path)['sha256']}
    envelope = {
        'schema_version': 1,
        'kind': ENVELOPE_KIND,
        'profile_id': profile_id,
        'artifacts': refs,
        'models': profile['models'],
    }
    documents, bindings = _read_artifacts(envelope, profile)
    _verify_lifecycle(documents, profile, bindings)
    _installation_and_source(documents, profile)
    envelope['payload_manifest_sha256'] = _digest(_models(documents, profile))
    _evidence(envelope)
    target = Path(output).expanduser().resolve()
    _require(
        target != ROOT and ROOT not in target.parents and not target.exists(),
        'output must be new and external',
    )
    protected = [Path(row['snapshot_path']) for row in documents['progress']['models']]
    protected.extend(
        Path(value['installation_root']['resolved_path'])
        for value in documents['installation_before'].values()
        if value
    )
    _require(
        not any(target == root or root in target.parents for root in protected),
        'output cannot modify snapshots or installations',
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(envelope, stream, indent=2)
        stream.write('\n')
    return {'kind': KIND, 'path': str(target), 'sha256': _file(target)['sha256']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True)
    parser.add_argument(
        '--artifact',
        action='append',
        required=True,
        help='NAME=/absolute/original-file; repeat for all eight',
    )
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    artifacts = {}
    for value in args.artifact:
        name, sep, path = value.partition('=')
        _require(sep and name not in artifacts, 'invalid or duplicate artifact argument')
        artifacts[name] = path
    print(json.dumps(create_envelope(args.profile, artifacts, args.output)))


if __name__ == '__main__':
    main()
