"""Filesystem-only preparation evidence fixtures; no model/SDK is executed."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import asset_access
import processor_inputs as processor
import runtime_context
import upstream_inventory
from _framework_receipts import distribution


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def processor_fixture(tmp_path, monkeypatch):
    original = json.loads(processor.PROFILE_LOCK.read_bytes())['profiles']['swift-processors-7768-v1']
    profile = copy.deepcopy(original)
    profile_id = 'host-only-processor-fixture'
    site = tmp_path / 'sdk-site'
    metadata = {
        name: distribution(site, name, version)
        for name, version in [('ms-swift', '4.5.2'), ('trl', '0.26.2')]
    }
    source = site / 'swift'
    (source / 'utils').mkdir(parents=True)
    (source / '__init__.py').write_bytes(b'# Host-only Swift source fixture; never imported\n')
    (source / 'utils/hub_utils.py').write_bytes(
        b'def safe_snapshot_download(*args, **kwargs):\n    raise AssertionError("never executed")\n'
    )
    source_map = upstream_inventory.inventory(source)
    monkeypatch.setattr(upstream_inventory, 'check', lambda: {'commit': profile['upstream_commit']})
    monkeypatch.setattr(upstream_inventory, 'expected_payload', lambda: source_map)
    monkeypatch.syspath_prepend(str(site))
    before, errors = runtime_context.installation_snapshot(['ms-swift', 'trl'])
    assert not errors
    profile.update(
        installation_versions={'ms-swift': '4.5.2', 'trl': '0.26.2'},
        upstream_files=len(source_map),
        sdk_source_sha256=source_map[profile['sdk_source']],
    )
    roots = []
    rows = []
    immutable = []
    for index, name in enumerate(profile['models']):
        root = tmp_path / 'models' / str(index)
        snapshot = root / 'snapshots/master'
        snapshot.mkdir(parents=True)
        files = {}
        for relative, value in [
            ('config.json', b'{}'),
            ('tokenizer.json', b'{"tokenizer":"fixture"}'),
            ('remote_processor.py', b'# Host-only remote code fixture, never imported\n'),
            ('encoding/tests/test_output_1.txt', b'original golden fixture\n'),
        ]:
            path = snapshot / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
            files[relative] = {'bytes': len(value), 'sha256': hashlib.sha256(value).hexdigest()}
            immutable.append({'root': index, 'path': path.relative_to(root).as_posix(), **files[relative]})
        roots.append(root)
        rows.append(
            dict(
                model=name,
                status='downloaded',
                download_model=False,
                requested_revision=None,
                source=profile['source_commit'],
                sdk_api=profile['sdk_api'],
                started_at='fixture-start',
                finished_at='fixture-end',
                candidate_device_support=False,
                snapshot_path=str(snapshot.resolve()),
                files=files,
            )
        )
    profile['model_payloads'] = {
        row['model']: {
            'files': len(row['files']),
            'bytes': sum(value['bytes'] for value in row['files'].values()),
        }
        for row in rows
    }
    profile.update(
        payload_files=sum(len(row['files']) for row in rows),
        payload_bytes=sum(value['bytes'] for row in rows for value in row['files'].values()),
    )
    evidence = tmp_path / 'originals'
    evidence.mkdir()
    artifacts = {
        name: evidence / (name + ('.py' if name == 'generator' else '.sh' if name == 'batch' else '.json'))
        for name in processor._ARTIFACTS
    }
    artifacts['generator'].write_bytes(b'# Host-only fixture producer, never executed\n')
    artifacts['batch'].write_bytes(b'# Host-only fixture batch, never submitted\n')
    save(artifacts['installation_before'], before)
    save(artifacts['installation_after'], before)
    save(artifacts['progress'], dict(models=rows, device_support_granted=False, host_contract_fixture=True))
    save(
        artifacts['completion'],
        dict(
            status='passed',
            installation_unchanged=True,
            upstream_source_unchanged=True,
            source=profile['source_commit'],
            model_count=len(rows),
            method=profile['method'],
            upstream_source_sha256=source_map,
            policy_events=[],
        ),
    )
    save(
        artifacts['terminal'],
        dict(
            job=profile['job'],
            state='COMPLETED',
            query_exit_code=0,
            actual_scheduler_response='JobId=7768 JobState=COMPLETED ExitCode=0:0',
            host_contract_fixture=True,
        ),
    )
    save(
        artifacts['submission'],
        dict(
            job=profile['job'],
            actual_sbatch_response='7768',
            batch_copy=str(artifacts['batch'].resolve()),
            batch_sha256=asset_access._sha(artifacts['batch']),
            host_contract_fixture=True,
        ),
    )
    profile['artifacts_sha256'] = {name: asset_access._sha(path) for name, path in artifacts.items()}
    lock = tmp_path / 'profile-lock.json'
    save(lock, dict(schema_version=1, profiles={profile_id: profile}))
    monkeypatch.setattr(processor, 'PROFILE_LOCK', lock)
    receipt = processor.create_envelope(profile_id, artifacts, tmp_path / 'derived/envelope.json')
    manifest = tmp_path / 'inputs.json'
    value = dict(
        schema_version=1,
        cache_roots=list(map(str, roots)),
        immutable_files=immutable,
        input_receipts=[receipt],
    )
    save(manifest, value)

    def resign(name, mutate):
        document = json.loads(artifacts[name].read_bytes())
        mutate(document)
        save(artifacts[name], document)
        profile['artifacts_sha256'][name] = asset_access._sha(artifacts[name])
        save(lock, dict(schema_version=1, profiles={profile_id: profile}))
        envelope = json.loads(Path(receipt['path']).read_bytes())
        envelope['artifacts'][name]['sha256'] = profile['artifacts_sha256'][name]
        save(Path(receipt['path']), envelope)
        receipt['sha256'] = asset_access._sha(Path(receipt['path']))
        value['input_receipts'] = [receipt]
        save(manifest, value)

    def resign_envelope(mutate):
        envelope = json.loads(Path(receipt['path']).read_bytes())
        mutate(envelope)
        save(Path(receipt['path']), envelope)
        receipt['sha256'] = asset_access._sha(Path(receipt['path']))
        value['input_receipts'] = [receipt]
        save(manifest, value)

    return SimpleNamespace(
        manifest=manifest,
        value=value,
        receipt=receipt,
        profile=profile,
        profile_id=profile_id,
        roots=roots,
        rows=rows,
        source=source,
        metadata=metadata,
        artifacts=artifacts,
        resign=resign,
        resign_envelope=resign_envelope,
    )
