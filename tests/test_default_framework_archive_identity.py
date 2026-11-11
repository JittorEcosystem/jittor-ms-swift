"""Host-only checks for narrowly pinned default f4 archive identity.

Fixtures use temporary package metadata and tiny files only. They do not import,
install, compile, or execute Jittor or Torch.
"""
import base64
import csv
import hashlib
import io
import json
from importlib.metadata import PathDistribution
from pathlib import Path

import pytest

from protocol_runtime import _distribution_identity, validate_framework_identity
from unit_recipe import default_framework_archives

ROOT = Path(__file__).resolve().parents[1]
PIN = '507742d6c03fcad9a8609d078811dc5c4f7eea00'
CORE_URL = f'https://codeload.github.com/King-Wood-Shen/jittor/tar.gz/{PIN}'


def _digest(data):
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()


def _fixture(tmp_path, name, direct_url):
    site = tmp_path / 'site'
    info_name = 'jittor-2.0.2.dist-info' if name == 'jittor' else 'jittor_compat-2.0.2.dist-info'
    owned = 'jittor/__init__.py' if name == 'jittor' else 'jittor/compat/__init__.py'
    info = site / info_name
    payload = {
        owned: b'# Host-only package fixture; no runtime code.\n',
        f'{info_name}/METADATA': f'Name: {name}\nVersion: 2.0.2\n'.encode(),
        f'{info_name}/direct_url.json': json.dumps(direct_url, sort_keys=True).encode(),
    }
    for relative, content in payload.items():
        path = site / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    rows = []
    for relative, content in payload.items():
        rows.append((relative, 'sha256=' + _digest(content), str(len(content))))
    rows.append((f'{info_name}/RECORD', '', ''))
    stream = io.StringIO()
    csv.writer(stream, lineterminator='\n').writerows(rows)
    info.mkdir(parents=True, exist_ok=True)
    (info / 'RECORD').write_text(stream.getvalue(), encoding='utf-8', newline='')
    return site, site / owned, PathDistribution(info)


def _archive(url=CORE_URL, digest='a' * 64, subdirectory=None):
    value = {'url': url, 'sha256': digest, 'subdirectory': subdirectory}
    direct = {'url': url, 'archive_info': {'hashes': {'sha256': digest}}}
    if subdirectory is not None:
        direct['subdirectory'] = subdirectory
    return value, direct


def test_default_archive_lock_exposes_only_exact_pinned_core_and_compat():
    config = json.loads((ROOT / 'compatibility.json').read_text(encoding='utf-8'))
    assert config['framework_source_commit'] == PIN
    archives = default_framework_archives(PIN, root=ROOT)
    assert set(archives) == {'jittor', 'jittor-compat'}
    assert archives['jittor'] == {
        'url': CORE_URL, 'sha256': archives['jittor']['sha256'], 'subdirectory': None}
    assert archives['jittor-compat'] == {
        'url': CORE_URL, 'sha256': archives['jittor-compat']['sha256'], 'subdirectory': 'compat'}
    for item in archives.values():
        assert len(item['sha256']) == 64
        assert all(c in '0123456789abcdef' for c in item['sha256'])
    assert default_framework_archives('0' * 40, root=ROOT) == {}


@pytest.mark.parametrize(('name', 'subdirectory'), [('jittor', None), ('jittor-compat', 'compat')])
def test_exact_archive_url_digest_subdirectory_and_module_owner_are_accepted(tmp_path, name, subdirectory):
    expected, direct = _archive(subdirectory=subdirectory)
    site, module, dist = _fixture(tmp_path, name, direct)
    actual = _distribution_identity(name, module, PIN, dist=dist, expected_archive=expected)
    assert actual['source_archive'] == expected
    assert actual['version'] == '2.0.2'
    assert actual['files_sha256']
    assert actual['module_file'] == str(module.resolve())


def test_controller_reopens_both_actual_archive_distribution_records(tmp_path):
    identities = {}
    archives = {}
    for index, (name, subdirectory) in enumerate((('jittor', None), ('jittor-compat', 'compat'))):
        expected, direct = _archive(digest=chr(ord('a') + index) * 64, subdirectory=subdirectory)
        _, module, dist = _fixture(tmp_path / name, name, direct)
        identities[name] = _distribution_identity(name, module, PIN, dist=dist, expected_archive=expected)
        archives[name] = expected
    validate_framework_identity(identities, PIN, expected_archives=archives)
    forged = json.loads(json.dumps(identities))
    forged['jittor-compat']['source_archive']['subdirectory'] = None
    with pytest.raises(ValueError):
        validate_framework_identity(forged, PIN, expected_archives=archives)


@pytest.mark.parametrize('fault', ['url', 'digest', 'subdirectory', 'missing_digest', 'mixed_vcs'])
def test_archive_mode_rejects_wrong_or_incomplete_provenance(tmp_path, fault):
    expected, direct = _archive(subdirectory='compat')
    if fault == 'url':
        direct['url'] = 'https://example.invalid/fork/tar.gz/' + PIN
    elif fault == 'digest':
        direct['archive_info']['hashes']['sha256'] = 'b' * 64
    elif fault == 'subdirectory':
        direct['subdirectory'] = 'other'
    elif fault == 'missing_digest':
        direct['archive_info']['hashes'].pop('sha256')
    elif fault == 'mixed_vcs':
        direct['vcs_info'] = {'vcs': 'git', 'commit_id': PIN}
    _, module, dist = _fixture(tmp_path, 'jittor-compat', direct)
    with pytest.raises(ValueError):
        _distribution_identity('jittor-compat', module, PIN, dist=dist, expected_archive=expected)


def test_archive_is_not_accepted_by_the_default_vcs_only_protocol(tmp_path):
    _, direct = _archive()
    _, module, dist = _fixture(tmp_path, 'jittor', direct)
    with pytest.raises(ValueError, match='VCS'):
        _distribution_identity('jittor', module, PIN, dist=dist)


def test_vcs_default_still_requires_exact_commit_and_records_files(tmp_path):
    direct = {'url': 'https://github.com/King-Wood-Shen/jittor.git',
              'vcs_info': {'vcs': 'git', 'commit_id': PIN}}
    _, module, dist = _fixture(tmp_path, 'jittor', direct)
    actual = _distribution_identity('jittor', module, PIN, dist=dist)
    assert actual['commit'] == PIN
    assert 'source_archive' not in actual


def test_vcs_default_rejects_a_different_commit(tmp_path):
    direct = {'url': 'https://github.com/King-Wood-Shen/jittor.git',
              'vcs_info': {'vcs': 'git', 'commit_id': '0' * 40}}
    _, module, dist = _fixture(tmp_path, 'jittor', direct)
    with pytest.raises(ValueError, match='VCS'):
        _distribution_identity('jittor', module, PIN, dist=dist)


def test_wrong_module_owner_and_changed_record_payload_are_rejected(tmp_path):
    expected, direct = _archive()
    _, module, dist = _fixture(tmp_path / 'owner', 'jittor', direct)
    with pytest.raises(ValueError):
        _distribution_identity('jittor', module.parent / 'foreign.py', PIN,
                               dist=dist, expected_archive=expected)

    _, module, dist = _fixture(tmp_path / 'payload', 'jittor', direct)
    module.write_bytes(b'tampered bytes\n')
    with pytest.raises(ValueError):
        _distribution_identity('jittor', module, PIN, dist=dist, expected_archive=expected)
