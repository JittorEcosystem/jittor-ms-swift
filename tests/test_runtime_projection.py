"""Filesystem projection provenance host contracts; never device evidence."""

import copy
import base64
import csv
import hashlib
import io
import json
from importlib.metadata import PathDistribution
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

import runtime_context as runtime
import runtime_projection as projection
from _framework_receipts import metadata
from _projection_fixture import bind, projection_fixture


def test_exact_owned_runtime_copy_is_separate_from_unchanged_installed_torch(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with runtime._installation_guard(item.config, item.record, ('torch',), state):
        bind(item, state)
    record = item.record
    assert record['installation_identity_verified']
    assert record['installation_identity_changes'] == {}
    assert record['installation_identity_before']['torch']['version'] == '2.7.1'
    assert record['installation_identity_before'] == record['installation_identity_after']
    assert record['installation_discovery']['after']['torch']['version'] == '2.11.0'
    assert record['runtime_metadata_projection']['distribution_identity']['version'] == '2.11.0'
    assert runtime.installation_receipt_valid(record)


def test_archive_projection_reopens_the_locked_installation_and_rejects_scope_or_receipt_changes(
    tmp_path, monkeypatch
):
    from protocol_runtime import _distribution_identity
    from unit_recipe import default_framework_archives

    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    config = json.loads((Path(__file__).resolve().parents[1] / 'compatibility.json').read_bytes())
    pin = config['framework_source_commit']
    record = item.record
    record.update(framework_source_commit=pin, compat_source_commit=pin)
    for name, archive in default_framework_archives(pin).items():
        old = record['framework_identity'][name]
        directory = Path(old['metadata_directory'])
        direct = {'url': archive['url'], 'archive_info': {'hashes': {'sha256': archive['sha256']}}}
        if archive['subdirectory'] is not None:
            direct['subdirectory'] = archive['subdirectory']
        payload = json.dumps(direct).encode()
        path = directory / 'direct_url.json'
        path.write_bytes(payload)
        relative = path.relative_to(item.site).as_posix()
        receipt = directory / 'RECORD'
        rows = list(csv.reader(io.StringIO(receipt.read_text())))
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b'=').decode()
        (row,) = (row for row in rows if row[0] == relative)
        row[1:] = ['sha256=' + digest, str(len(payload))]
        stream = io.StringIO()
        csv.writer(stream, lineterminator='\n').writerows(rows)
        receipt.write_bytes(stream.getvalue().encode())
        record['framework_identity'][name] = _distribution_identity(
            name, old['module_file'], pin, dist=PathDistribution(directory), expected_archive=archive
        )
    with runtime._installation_guard(item.config, record, ('torch',), state):
        bind(item, state)
    assert record['installation_identity_verified'] and runtime.installation_receipt_valid(record)
    scoped = copy.deepcopy(record)
    scoped['framework_source_profile'] = {'id': 'local-source'}
    assert not projection.receipt_valid(scoped)
    forged = copy.deepcopy(record)
    forged['framework_identity']['jittor-compat']['source_archive']['sha256'] = '0' * 64
    assert not projection.receipt_valid(forged)
    owner = Path(record['framework_identity']['jittor-compat']['metadata_directory'])
    direct = json.loads((owner / 'direct_url.json').read_bytes())
    direct['subdirectory'] = 'unrelated'
    (owner / 'direct_url.json').write_bytes(json.dumps(direct).encode())
    assert not projection.receipt_valid(record)


@pytest.mark.parametrize(
    'field',
    [
        'installation_discovery',
        'installation_bootstrap_discovery',
        'runtime_metadata_projection',
        'runtime_metadata_projection_after',
    ],
)
def test_claimed_success_missing_projection_or_raw_evidence_is_rejected(tmp_path, monkeypatch, field):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with runtime._installation_guard(item.config, item.record, ('torch',), state):
        bind(item, state)
    forged = copy.deepcopy(item.record)
    del forged[field]
    assert runtime.installation_receipt_valid(forged) is False


@pytest.mark.parametrize(
    'field', ['source_files', 'resource_sources', 'deployed_files', 'process_owner', 'owner_record_sha256']
)
def test_resigned_boolean_or_incomplete_source_ledger_cannot_pass(tmp_path, monkeypatch, field):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with runtime._installation_guard(item.config, item.record, ('torch',), state):
        bind(item, state)
    forged = copy.deepcopy(item.record)
    proof = forged['runtime_metadata_projection']
    proof.pop(field)
    proof['verified'] = True
    proof['manifest_sha256'] = projection._digest({k: v for k, v in proof.items() if k != 'manifest_sha256'})
    forged['runtime_metadata_projection_after'] = copy.deepcopy(proof)
    assert runtime.installation_receipt_valid(forged) is False


@pytest.mark.parametrize(
    'target',
    [
        'entry',
        'METADATA',
        'top_level.txt',
        'extra-RECORD',
        'source-resource',
        'source-code',
        'manifest',
        'replace-identical',
        'replace-directory',
    ],
)
def test_pytest_projection_or_resource_changes_fail_after_closure(tmp_path, monkeypatch, target):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            bind(item, state)
            if target == 'entry':
                path = item.generated / 'torch/__init__.py'
            elif target in ('METADATA', 'top_level.txt'):
                path = item.directory / target
            elif target == 'extra-RECORD':
                path = item.directory / 'RECORD'
            elif target == 'source-resource':
                path = item.root / 'shim/resources/torch_dist_info/METADATA'
            elif target == 'source-code':
                path = item.root / 'shim/runtime.py'
            elif target == 'manifest':
                item.record['runtime_metadata_projection']['classification'] = 'tampered'
                path = None
            elif target == 'replace-directory':
                saved = item.directory.with_name('previous-metadata')
                item.directory.rename(saved)
                shutil.copytree(saved, item.directory)
                path = None
            else:
                path = item.directory / 'METADATA'
                replacement = path.with_name('replacement')
                replacement.write_bytes(path.read_bytes())
                replacement.replace(path)
                path = None
            if path is not None:
                with path.open('ab') as stream:
                    stream.write(b'\nchanged\n')
    assert item.record['installation_identity_verified'] is False
    assert item.record['installation_discovery']['after']['torch']
    assert item.record['runtime_guard_errors']
    assert not runtime.installation_receipt_valid(item.record)


@pytest.mark.parametrize('fault', ['fake-context', 'wrong-owner', 'fake-registry', 'wrong-site'])
def test_similar_names_or_forged_install_ownership_are_not_projection_proof(tmp_path, monkeypatch, fault):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with pytest.raises(ValueError, match='Runtime metadata projection'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            item.deploy()
            if fault == 'fake-context':
                item.torch._torch_compat_install_context = SimpleNamespace(**vars(item.context))
            elif fault == 'wrong-owner':
                item.context.native_backend = object()
            elif fault == 'fake-registry':
                item.context.registry = SimpleNamespace(**vars(item.registry))
            else:
                item.result['shim_site'] = str(tmp_path / 'forged/site-packages')
            runtime._bind_runtime_projection(item.record, state, (item.torch, item.jt))
    assert item.record['installation_identity_verified'] is False


def test_copied_unknown_path_is_still_an_installation_change(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            bind(item, state)
            fake = tmp_path / 'looks-like-runtime/site-packages'
            shutil.copytree(item.directory, fake / item.directory.name)
            sys.path.insert(0, str(fake))
    assert 'torch' in item.record['installation_identity_changes']


def test_bootstrap_true_torch_drift_is_rejected_before_any_test_body(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    ran = []
    with pytest.raises(RuntimeError, match='during framework bootstrap'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            item.deploy()
            (item.real / 'RECORD').write_bytes(b'changed during bootstrap')
            runtime._bind_runtime_projection(item.record, state, (item.torch, item.jt))
            ran.append('test')
    assert ran == [] and not item.record['installation_identity_verified']


def test_original_exception_stays_primary_when_projection_is_changed(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    original = LookupError('original test failure')
    with pytest.raises(LookupError) as captured:
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            bind(item, state)
            (item.directory / 'RECORD').write_bytes(b'changed')
            raise original
    assert captured.value is original
    assert item.record['installation_discovery']['after']
    assert item.record['installation_identity_verified'] is False


def test_native_has_no_generated_metadata_exception(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    item.record['backend'] = 'torch'
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(item.config, item.record, ('torch',)):
            item.deploy()
    assert item.record['installation_identity_verified'] is False
    assert 'runtime_metadata_projection' not in item.record


def test_unknown_bootstrap_provenance_cannot_filter_a_physical_directory(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with pytest.raises(RuntimeError, match='during framework bootstrap'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            item.deploy()
            item.record.pop('framework_identity')
            runtime._bind_runtime_projection(item.record, state, (item.torch, item.jt))
    assert item.record['installation_identity_verified'] is False
    assert 'runtime_metadata_projection' not in item.record


def test_missing_projected_row_cannot_be_filled_by_a_boolean_label(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with runtime._installation_guard(item.config, item.record, ('torch',), state):
        bind(item, state)
    forged = copy.deepcopy(item.record)
    forged['installation_discovery']['after']['torch'] = forged['installation_identity_after']['torch']
    forged['installation_identity_verified'] = True
    assert not runtime.installation_receipt_valid(forged)


def test_source_hash_resigning_cannot_override_the_actual_owner_record(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with runtime._installation_guard(item.config, item.record, ('torch',), state):
        bind(item, state)
    forged = copy.deepcopy(item.record)
    source = item.root / 'shim/resources/torch_dist_info/METADATA'
    source.write_bytes(source.read_bytes() + b'\nChanged: unrecorded\n')
    target = item.directory / 'METADATA'
    target.write_bytes(source.read_bytes())
    key = 'shim/resources/torch_dist_info/METADATA'
    facts = projection._facts(source)
    forged['framework_identity']['jittor-compat']['files_sha256']['jittor/compat/' + key] = facts['sha256']
    proof = forged['runtime_metadata_projection']
    proof['resource_sources'][key] = facts
    proof['deployed_files'][key] = projection._facts(target)
    proof['manifest_sha256'] = projection._digest({k: v for k, v in proof.items() if k != 'manifest_sha256'})
    forged['runtime_metadata_projection_after'] = copy.deepcopy(proof)
    assert not runtime.installation_receipt_valid(forged)


def test_shadowed_original_torch_remains_guarded_beside_the_projection(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    second = tmp_path / 'second-installed'
    metadata(second)
    monkeypatch.syspath_prepend(str(second))
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            bind(item, state)
            (item.real / 'RECORD').write_bytes(b'original shadowed Torch changed')
    assert item.record['installation_identity_verified'] is False
    assert 'distribution_candidates' in item.record['installation_identity_changes']['torch']


def test_projection_cannot_be_an_exception_inside_the_original_installation(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with pytest.raises(ValueError, match='overlaps an original installation'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            item.deploy()
            # Match the deployment shape, but put it under the already bound
            # actual installation root: that is not a disposable runtime site.
            inside = item.site / 'runtime'
            shutil.copytree(item.runtime, inside)
            item.result.update(runtime_root=str(inside), shim_site=str(inside / 'site-packages'))
            sys.path.insert(0, str(inside / 'site-packages'))
            runtime._bind_runtime_projection(item.record, state, (item.torch, item.jt))
    assert item.record['installation_identity_verified'] is False


def test_public_raw_before_record_cannot_rewrite_the_original_baseline(tmp_path, monkeypatch):
    item = projection_fixture(tmp_path, monkeypatch)
    state = {}
    with pytest.raises(RuntimeError, match='installation identity changed'):
        with runtime._installation_guard(item.config, item.record, ('torch',), state):
            bind(item, state)
            item.record['installation_discovery']['before']['torch'] = None
    assert item.record['installation_discovery']['before']['torch']['version'] == '2.7.1'
    assert item.record['installation_identity_verified'] is False
